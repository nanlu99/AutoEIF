"""A deterministic plain-English rendering of a typed specification.

``render_spec(spec_dict)`` is a pure function from the JSON-like specification
to text. No model is involved, nothing is read from the environment, and
nothing is written: it cannot change a verdict, a certificate or a report hash,
and no pipeline module imports it.

Its purpose is the confirmation step of the natural-language path. A
translator (outside the trust boundary) proposes a specification; the user must
confirm it before AutoEIF runs; raw JSON is a poor thing to confirm. The
rendering states, in ordinary statistical English with precise notation,

* the observed data (coordinates, roles, declared types and supports),
* the model assumptions (sampling, independence, positivity, conditional
  independence, restrictions, reference law),
* the target functional Ψ(P) written out, and
* what AutoEIF takes as given without checking.

**Nothing is silently dropped.** Every field of the input is accounted for in
one of three ways: shown literally, rephrased as notation or prose (the Ψ formula
for a polynomial's terms, a typed assumption as a sentence), or listed verbatim under "Fields not rendered" (a field
this renderer does not understand). ``_comment`` entries are inert by the
parser's contract and are only counted. :func:`render_spec_report` returns the
accounting (``literal`` / ``rephrased`` / ``not_rendered``) next to the text so
that a test can check it independently.

The text is built from the PARSED object (``ProblemSpec.from_dict``) wherever a
default may have been applied, so it describes what AutoEIF will do, not
what the file happens to say.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from .spec import ProblemSpec, SpecError

__all__ = ["SpecRendering", "render_spec", "render_spec_report"]

_COMMENT = "_comment"
Path = Tuple[Any, ...]

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(", ", ": "))


def _scalar(value: Any) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def _fmt(value: Any) -> str:
    """One value as text. Strings are shown as written; everything else as JSON."""
    if isinstance(value, str):
        return value
    if _scalar(value):
        return json.dumps(value)
    if isinstance(value, (list, tuple)):
        if not value:
            return "(none)"
        if all(_scalar(v) for v in value):
            return ", ".join(_fmt(v) for v in value)
    return _json(value)


def _num(value: Any) -> str:
    if isinstance(value, Fraction):
        return str(value.numerator) if value.denominator == 1 else str(value)
    return str(value)


def _names(value: Any) -> str:
    if isinstance(value, str):
        return value
    return ", ".join(str(v) for v in value)


def _label(key: str) -> str:
    return key.replace("_", " ")


def _pointer(path: Path) -> str:
    return "/" + "/".join(str(p) for p in path)


class _Account:
    """Which parts of the input have been accounted for, and how."""

    def __init__(self) -> None:
        self.literal: set[Path] = set()
        self.rephrased: set[Path] = set()
        self.comments = 0

    def lit(self, *path: Any) -> None:
        self.literal.add(tuple(path))

    def rephrase(self, *path: Any) -> None:
        self.rephrased.add(tuple(path))

    def _claimed(self) -> set[Path]:
        return self.literal | self.rephrased

    def residual(self, node: Any, path: Path = ()) -> List[Tuple[Path, Any]]:
        """Minimal unaccounted-for sub-trees of ``node``, in a fixed order."""
        claimed = self._claimed()
        for i in range(len(path) + 1):
            if path[:i] in claimed:
                return []
        if isinstance(node, Mapping):
            out: List[Tuple[Path, Any]] = []
            partial = any(c[:len(path)] == path for c in claimed)
            for k in sorted(node, key=str):
                if k == _COMMENT:
                    continue
                if not partial:
                    return [(path, _strip_comments(node))]
                out.extend(self.residual(node[k], path + (k,)))
            return out
        if isinstance(node, (list, tuple)):
            partial = any(c[:len(path)] == path for c in claimed)
            if not partial:
                return [(path, _strip_comments(node))]
            out = []
            for i, v in enumerate(node):
                out.extend(self.residual(v, path + (i,)))
            return out
        return [(path, node)]


def _strip_comments(node: Any) -> Any:
    if isinstance(node, Mapping):
        return {k: _strip_comments(v) for k, v in node.items() if k != _COMMENT}
    if isinstance(node, (list, tuple)):
        return [_strip_comments(v) for v in node]
    return node


def _count_comments(node: Any) -> int:
    if isinstance(node, Mapping):
        return sum((1 if k == _COMMENT else _count_comments(v)) for k, v in node.items())
    if isinstance(node, (list, tuple)):
        return sum(_count_comments(v) for v in node)
    return 0


def _inline(value: Any) -> Optional[str]:
    """A one-line form of ``value`` when it is short and flat enough, else ``None``."""
    if _scalar(value):
        return _fmt(value)
    if isinstance(value, (list, tuple)):
        if all(_scalar(v) for v in value):
            return _fmt(value)
        return None
    if isinstance(value, Mapping):
        parts = []
        for k, v in sorted(value.items(), key=lambda kv: str(kv[0])):
            if k == _COMMENT:
                continue
            one = _inline(v) if not isinstance(v, Mapping) else None
            if one is None:
                return None
            parts.append(f"{_label(str(k))} = {one}")
        line = "; ".join(parts)
        return line if len(line) <= 100 else None
    return None


def _tree(value: Any, indent: int, out: List[str], key: Optional[str] = None) -> None:
    """Render any JSON value as indented bullets; every leaf appears literally."""
    pad = " " * indent
    label = f"{pad}- {_label(key)}:" if key is not None else f"{pad}-"
    one = _inline(value)
    if one is not None:
        out.append(f"{label} {one}")
        return
    out.append(label)
    _children(value, indent + 2, out)


def _children(value: Any, indent: int, out: List[str]) -> None:
    if isinstance(value, Mapping):
        for k in sorted(value, key=str):
            if k != _COMMENT:
                _tree(value[k], indent, out, str(k))
    else:
        for v in value:
            _tree(v, indent, out)


# ---------------------------------------------------------------------------
# The target in words
# ---------------------------------------------------------------------------


def _sentence(kind: str, p: Mapping[str, Any]) -> Optional[str]:
    """A one-line reading of the target for the commonest kinds."""
    g = p.get
    lvl = lambda v: _num(v)  # noqa: E731
    table: Dict[str, Callable[[], str]] = {
        "constant": lambda: f"the constant {_num(g('value'))} (it does not depend on P)",
        "mean": lambda: f"the population mean of {g('of')}",
        "variance": lambda: f"the population variance of {g('of')}",
        "moment": lambda: f"the raw moment of order {g('power')} of {g('of')}",
        "covariance": lambda: f"the population covariance of {g('of')} and {g('other')}",
        "ratio_of_means": lambda: (
            f"the ratio of the mean of {g('numerator')} to the mean of {g('denominator')}"),
        "cdf": lambda: f"the probability that {g('of')} is at most {_num(g('at'))}",
        "iterated_mean": lambda: (
            f"the mean over {_names(g('given'))} of the conditional mean of {g('of')} given "
            f"{_names(g('given'))}"),
        "expected_conditional_variance": lambda: (
            f"the expected conditional variance of {g('of')} given {_names(g('given'))}"),
        "mar_mean": lambda: (
            f"the mean of {g('outcome')} among units with {g('indicator')}=1, standardised over "
            f"{g('covariate')}: the usual missing-at-random mean, which equals the full-data "
            f"mean of {g('outcome')} only if the missing-at-random assumption holds"),
        "potential_outcome_mean": lambda: (
            f"the mean of {g('outcome')} at {g('treatment')}={lvl(g('level'))}, standardised "
            f"over {g('covariate')} (the g-formula; it is the mean potential outcome only under "
            f"the identification assumptions)"),
        "ate": lambda: (
            f"the average treatment effect of {g('treatment')} on {g('outcome')}, adjusted for "
            f"{g('covariate')}: the g-formula mean at {g('treatment')}={lvl(p['levels'][0])} "
            f"minus the g-formula mean at {g('treatment')}={lvl(p['levels'][1])} (a causal effect "
            f"only under the identification assumptions)"),
        "polynomial_moment": lambda: "a polynomial in raw moments of the observed coordinates",
        "ratio_of_polynomials": lambda: (
            "a ratio of two polynomials in raw moments of the observed coordinates"),
        "estimating_equation": lambda: (
            f"the parameter {g('parameter')}, defined as the root in the stated bracket of the "
            f"population estimating equation E_P[U(O, {g('parameter')})] = 0"),
        "fixed_reference_selected_mean": lambda: (
            f"the mean of {g('outcome')} among units with {g('indicator')}=1, averaged over a "
            f"FIXED, known reference law for {g('covariate')} (the reference law does not move "
            f"with P)"),
        "optimal_rule_value": lambda: (
            f"the mean outcome under the better of the two treatment levels, "
            f"for each value of {g('covariate')}"),
        "expression": lambda: "a functional given by a typed target program",
    }
    fn = table.get(kind)
    if fn is None:
        return None
    try:
        return fn()
    except (KeyError, TypeError, IndexError):
        return None


# Estimand fields the renderer understands, in display order. A field that is
# not here is never silently dropped: it is listed under "Fields not rendered".
_ESTIMAND_FIELDS: Tuple[str, ...] = (
    "outcome", "treatment", "covariate", "indicator", "of", "other", "given",
    "numerator", "denominator", "at", "power", "value", "level", "levels",
    "parameter", "bracket", "hypotheses", "delta", "epsilon", "gamma",
    "mediator", "intermediate", "population", "active", "control",
    "event", "time", "state", "action", "reward", "next_state", "stages",
    "policy", "initial_law", "state_measure", "normalisation",
    "intervention_density", "covariate_levels", "reference_measure",
    "reference_law", "reference_density", "selected_density", "regression",
    "density_table_sha256", "treatment_levels", "indicator_levels", "scale",
    "score", "terms", "program", "version",
)
# Fields whose content is written out by the Ψ formula itself (not as a setting).
_FORMULA_FIELDS = ("score", "terms", "program")

# How a field that names a coordinate reads as a role.
_ROLE_WORDS = {"of": "variable the target is about", "other": "second variable",
               "given": "conditioned on"}

_DISCHARGE_GLOSS = {
    "identification": "identification assumption, asserted and not checked",
    "model": "model assumption, asserted and not checked",
    "regularity": "analytic condition taken as a hypothesis",
    "unverified": "acknowledged and not checked",
    "structural": "enforced by AutoEIF",
    "proved": "proved inside the certificate",
}


def _kind_words(kind: str) -> str:
    return {
        "nonparametric": ("No restriction on the law P beyond the assumptions listed below "
                          "(a locally nonparametric model)."),
        "factorized": ("The law P factorises as a chain of conditional laws, one factor per "
                       "coordinate; each factor is marked unrestricted, known or parametric."),
        "score_span": ("A restricted model: its tangent space is the closed span of the centred "
                       "generator coordinates, a proper subspace of all mean-zero functions."),
        "nmdp": ("Kallus and Uehara's non-Markov decision-process model: every factor of the "
                 "trajectory is unknown and free, and each reads the whole history."),
        "mdp": ("Kallus and Uehara's Markov decision-process model: transitions, emission and "
                "behaviour policy read only the current state and action."),
        "cox_proportional_hazards": ("The Cox proportional-hazards model under right "
                                     "censoring; the baseline hazard, the censoring law and the "
                                     "covariate law are unrestricted."),
        "gaussian_fixed_rank": ("A rank-restricted Gaussian matrix-mean model with known noise "
                                "covariance."),
    }.get(kind, "A model of kind '" + kind + "'.")


# ---------------------------------------------------------------------------
# The renderer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpecRendering:
    """The text and the accounting of every input field."""

    text: str
    #: JSON-pointer paths whose value is written out literally in the text.
    literal: Tuple[str, ...]
    #: Paths whose content is written out as notation or prose, not copied.
    rephrased: Tuple[str, ...]
    #: ``(path, verbatim JSON)`` for fields the renderer does not understand.
    not_rendered: Tuple[Tuple[str, str], ...]

    def __str__(self) -> str:  # pragma: no cover - convenience
        return self.text


def render_spec(spec: Mapping[str, Any]) -> str:
    """The plain-English reading of a typed specification (a pure function)."""
    return render_spec_report(spec).text


def render_spec_report(spec: Mapping[str, Any]) -> SpecRendering:
    """Render ``spec`` and report how each of its fields was accounted for.

    Raises :class:`autoeif.spec.SpecError` when the specification is not valid:
    only a valid one has a meaning to describe.
    """
    if not isinstance(spec, Mapping):
        raise SpecError("specification must be a mapping")
    parsed = ProblemSpec.from_dict(spec)
    parsed.validate()
    acct = _Account()
    est_raw: Mapping[str, Any] = spec["estimand"]
    mod_raw: Mapping[str, Any] = spec["model"]

    observed = _observed_data(parsed, est_raw, mod_raw, spec, acct)
    model = _model_section(parsed, mod_raw, spec, acct)
    target = _target_section(parsed, est_raw, acct)
    assumed = _assumed_section(parsed, acct)

    acct.comments = _count_comments(spec)
    unrendered = acct.residual(spec)

    lines: List[str] = [
        "PLAIN-ENGLISH READING OF THE SPECIFICATION",
        "Generated by a fixed function from the typed specification; no model is involved.",
        "It explains the specification and changes no verdict, certificate or report hash.",
        "",
    ]
    for title, body in (("1. Observed data", observed), ("2. Model assumptions", model),
                        ("3. Target functional", target),
                        ("4. What AutoEIF will assume", assumed)):
        lines.append(title)
        lines.extend("   " + b if b else "" for b in body)
        lines.append("")
    lines.append("5. Fields not rendered")
    if unrendered:
        lines.append("   The renderer does not understand these fields. They are shown verbatim,")
        lines.append("   and you must read them in the JSON above:")
        for path, value in unrendered:
            lines.append(f"   - {_pointer(path)}: {_json(value)}")
    else:
        lines.append("   (none)")
    if acct.comments:
        lines.append(f"   Comments ({_COMMENT}) in the file: {acct.comments}; the parser ignores "
                     "them and they are not reproduced.")
    text = "\n".join(lines).rstrip("\n") + "\n"
    return SpecRendering(
        text=text,
        literal=tuple(sorted(_pointer(p) for p in acct.literal)),
        rephrased=tuple(sorted(_pointer(p) for p in acct.rephrased)),
        not_rendered=tuple((_pointer(p), _json(v)) for p, v in unrendered),
    )


# -- 1. observed data ---------------------------------------------------------


def _observed_data(parsed: ProblemSpec, est: Mapping[str, Any], mod: Mapping[str, Any],
                   spec: Mapping[str, Any], acct: _Account) -> List[str]:
    obs = list(parsed.model.observation)
    acct.lit("model", "observation")
    out = [f"Each observation is O = ({', '.join(obs)}), drawn from an unknown law P.",
           "Coordinates and their roles in the target:"]
    roles: Dict[str, List[str]] = {c: [] for c in obs}
    for key in _ESTIMAND_FIELDS:
        if key not in est or key in _FORMULA_FIELDS or key == "stages":
            continue
        val = est[key]
        for name in ([val] if isinstance(val, str) else
                     [v for v in val if isinstance(v, str)] if isinstance(val, (list, tuple))
                     else []):
            role = _ROLE_WORDS.get(key, _label(key))
            if name in roles and role not in roles[name]:
                roles[name].append(role)
    stages = est.get("stages")
    if isinstance(stages, (list, tuple)):
        for i, stage in enumerate(stages):
            if isinstance(stage, (list, tuple)):
                for name in stage:
                    if isinstance(name, str) and name in roles:
                        roles[name].append(f"stage {i + 1}")
    for c in obs:
        out.append(f"- {c}: " + ("; ".join(roles[c]) if roles[c] else "observed"))
    discrete = [a.get("of") for a in parsed.model.structured_assumptions if a.kind == "discrete"]
    types: List[str] = []
    if discrete:
        types.append(f"Declared discrete (counting measure): {', '.join(discrete)}.")
    types.extend(_support_bits(parsed, est, mod))
    undeclared = [c for c in obs if c not in discrete]
    if undeclared:
        types.append(("No other type or support is declared for: " if types
                      else "No type or support is declared for: ") + ", ".join(undeclared) + ".")
    if types:
        out.append("Types and supports:")
        out.extend(f"- {t}" for t in types)
    return out


def _support_bits(parsed: ProblemSpec, est: Mapping[str, Any], mod: Mapping[str, Any]) -> List[str]:
    bits: List[str] = []
    kind = parsed.estimand.kind
    if "levels" in est and "treatment" in est:
        bits.append(f"{est['treatment']} takes the levels {_fmt(est['levels'])} in the target.")
    if "level" in est and "treatment" in est:
        bits.append(f"{est['treatment']} is fixed at the level {_fmt(est['level'])} in the target.")
    for lk, rk in (("treatment_levels", "treatment"), ("indicator_levels", "indicator")):
        if lk in est and isinstance(est[lk], (list, tuple)) and rk in est:
            bits.append(f"{est[rk]} takes values in {{{', '.join(_fmt(v) for v in est[lk])}}} "
                        f"(declared support).")
    if "state_measure" in est or kind in ("trajectory_policy_value", "discounted_policy_value"):
        sm = parsed.estimand.params.get("state_measure")
        if sm:
            bits.append(f"States use {sm} reference measure; actions are discrete.")
    if "covariate_levels" in est:
        bits.append(f"{est.get('covariate')} takes the levels {_fmt(est['covariate_levels'])}.")
    full = mod.get("full_data")
    if isinstance(full, Mapping) and isinstance(full.get("support"), Mapping):
        for c in sorted(full["support"]):
            bits.append(f"{c} (full data) has support {_fmt(full['support'][c])}.")
    return bits


# -- 2. model -----------------------------------------------------------------


def _model_section(parsed: ProblemSpec, mod: Mapping[str, Any], spec: Mapping[str, Any],
                   acct: _Account) -> List[str]:
    m = parsed.model
    out: List[str] = []
    if "kind" in mod:
        acct.lit("model", "kind")
    out.append(f"Model class: {m.kind}"
               + ("" if "kind" in mod else " (the default; 'model.kind' was omitted)")
               + ". " + _kind_words(m.kind))
    if m.kind != "gaussian_fixed_rank":
        try:
            out.append("Tangent space: " + m.tangent.describe() + ".")
        except Exception:  # a description is a courtesy, never a gate
            pass

    # Sampling.
    out.append("Sampling and independence:")
    declared_iid = any(a.kind == "iid" for a in m.structured_assumptions)
    if "sampling_design" in spec:
        acct.lit("sampling_design")
        out.append("A sampling design is declared:")
        _children(spec["sampling_design"], 1, out)
    elif declared_iid:
        out.append("- The observations are declared i.i.d. copies of O (typed assumption).")
    else:
        out.append("- No sampling design is declared, and absence does not declare i.i.d.; "
                   "check the stated assumptions below for an independence statement.")
    if "inference_request" in spec:
        acct.lit("inference_request")
        out.append("An inference request is declared:")
        _children(spec["inference_request"], 1, out)

    # Factors / restrictions.
    if "factors" in mod:
        acct.lit("model", "factors")
        out.append("Factorisation of P (one factor per coordinate, in order):")
        for f in mod["factors"]:
            given = f.get("given", [])
            cond = f" | {_names(given)}" if given else ""
            status = f.get("status", "unrestricted")
            gloss = {"unrestricted": "unrestricted (estimated freely)",
                     "known": "known exactly (not estimated)",
                     "parametric": "parametric"}.get(status, status)
            extra = ""
            if f.get("generators"):
                extra = f"; generators {_json(f['generators'])}"
            out.append(f"- p({f['of']}{cond}): {gloss}{extra}")
        if "conditional_independence" in mod:
            acct.lit("model", "conditional_independence")
            out.append("- A factor may condition on fewer coordinates than precede it: that is "
                       "declared as a conditional independence of the model, not a typo.")
    if "generator" in mod:
        acct.lit("model", "generator")
        out.append(f"Restriction: the tangent space is spanned by the centred "
                   f"{_fmt(mod['generator'].get('of'))}"
                   + (f" ({_json({k: v for k, v in mod['generator'].items() if k != 'of'})})"
                      if set(mod["generator"]) - {"of", _COMMENT} else "") + ".")
    gaussian_keys = ("version", "shape", "rank", "entry_layout", "known_covariance",
                     "row_permutation", "column_permutation")
    present = [k for k in gaussian_keys if k in mod]
    if present and m.kind == "gaussian_fixed_rank":
        out.append("Gaussian matrix-mean declaration:")
        for k in present:
            acct.lit("model", k)
            _tree(mod[k], 1, out, k)
    if "full_data" in mod:
        acct.lit("model", "full_data")
        out.append("A full-data model is declared; the observed-data model is its image under the "
                   "observation mechanism:")
        _children(mod["full_data"], 1, out)

    # Typed and free-text assumptions.
    if "structured_assumptions" in mod:
        acct.rephrase("model", "structured_assumptions")
    if m.structured_assumptions:
        out.append("Typed assumptions (asserted by you; AutoEIF does not establish them):")
        for sa in m.structured_assumptions:
            out.append(f"- {sa.describe()}  [{_DISCHARGE_GLOSS.get(sa.discharge, sa.discharge)}]")
    if "assumptions" in mod:
        acct.lit("model", "assumptions")
    if m.assumptions:
        out.append("Assumptions stated in words (reproduced verbatim; not checked by AutoEIF):")
        for a in m.assumptions:
            out.append(f"- {a}")
    if not m.structured_assumptions and not m.assumptions:
        out.append("No assumptions are stated beyond the model class.")

    # Reference law and the like are part of the estimand; point the reader there.
    if parsed.estimand.kind == "fixed_reference_selected_mean":
        out.append("Reference law: fixed and known (see the target); it does not move with P.")
    return out


# -- 3. target ----------------------------------------------------------------


def _target_section(parsed: ProblemSpec, est: Mapping[str, Any], acct: _Account) -> List[str]:
    e = parsed.estimand
    acct.lit("estimand", "kind")
    out: List[str] = []
    sentence = _sentence(e.kind, dict(e.params))
    out.append(f"Kind: {e.kind}." + (f" The target is {sentence}." if sentence else ""))
    out.append("Written out: " + e.describe())
    settings: List[str] = []
    for key in _ESTIMAND_FIELDS:
        if key not in est:
            continue
        if key in _FORMULA_FIELDS:
            acct.rephrase("estimand", key)
            continue
        if key in ("numerator", "denominator") and isinstance(est[key], Mapping):
            # A polynomial in moments: written out inside the formula.
            acct.rephrase("estimand", key)
            continue
        acct.lit("estimand", key)
        settings.append(f"- {_label(key)}: {_setting(key, est[key])}")
    defaults = []
    for k, v in sorted(e.params.items()):
        if k in est or k.endswith("_symbolic") or k.endswith("_name"):
            continue
        if isinstance(v, (str, int, bool, Fraction)) and not isinstance(v, type(None)):
            defaults.append(f"- {_label(k)} = {_num(v) if not isinstance(v, str) else v}")
    if settings:
        out.append("Settings as given:")
        out.extend(settings)
    if defaults:
        out.append("Defaults the parser fills in for omitted fields:")
        out.extend(defaults)
    return out


def _setting(key: str, value: Any) -> str:
    if key in ("treatment_levels", "indicator_levels") and isinstance(value, (list, tuple)):
        return "takes values in {" + ", ".join(_fmt(v) for v in value) + "} (declared support)"
    if key == "scale" and value == "log":
        return "log (the target is reported on the log scale, \u03b2 = log w)"
    if key == "scale" and value == "hazard_ratio":
        return "hazard_ratio (the target is reported on the hazard-ratio scale, w = exp(\u03b2))"
    if key == "reference_law" and isinstance(value, Mapping):
        pts, wts = value.get("points"), value.get("weights")
        if (isinstance(pts, (list, tuple)) and isinstance(wts, (list, tuple))
                and len(pts) == len(wts) and set(value) <= {"points", "weights", _COMMENT}
                and all(_scalar(x) for x in list(pts) + list(wts))):
            return "mass " + ", ".join(f"{_fmt(w)} on {_fmt(p)}" for p, w in zip(pts, wts))
    if key == "bracket" and isinstance(value, (list, tuple)) and len(value) == 2:
        return f"[{_fmt(value[0])}, {_fmt(value[1])}]"
    return _fmt(value)


# -- 4. what AutoEIF assumes -------------------------------------------------


def _assumed_section(parsed: ProblemSpec, acct: _Account) -> List[str]:
    out = [
        "- Everything listed under 'Model assumptions' is taken as given. AutoEIF reproduces "
        "it in the report and establishes none of it.",
        "- The efficient influence function is derived for the stated target in the stated "
        "model, not in a different one.",
    ]
    try:
        implied = parsed.estimand.assumptions()
    except Exception:
        implied = ()
    if implied:
        out.append("- Conditions the target itself needs in order to be defined or "
                   "pathwise differentiable:")
        out.extend(f"   - {a}" for a in implied)
    else:
        out.append("- The target adds no further condition of its own.")
    return out
