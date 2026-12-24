"""Shared helpers for the coordinate-name tests and the reserved-set derivation.

``generated_sources`` runs the pipeline on a specification up to the generated
certificate text (no Lean), and ``CORPUS`` is one representative specification
for every estimand family whose certificate binds user-chosen names.
``rename_spec`` renames coordinates, nuisances and parameters in a specification
dictionary by structure: a string equal to a name is replaced everywhere except
under the ``law`` key, where it names a measure rather than a coordinate.
"""
from __future__ import annotations

import copy
import re
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple

from autoeif.formal.prelude_pin import GENERATED_HELPER

# --------------------------------------------------------------------------
# Specifications
# --------------------------------------------------------------------------

_NP = "nonparametric"


def _obs(*names: str) -> Dict:
    return {"kind": _NP, "observation": list(names)}


def _poly_ratio(num: Sequence, den: Sequence, names: Sequence[str]) -> Dict:
    return {"estimand": {"kind": "ratio_of_polynomials",
                         "numerator": {"terms": [dict(t) for t in num]},
                         "denominator": {"terms": [dict(t) for t in den]}},
            "model": _obs(*names)}


def _expr(body: Dict, names: Sequence[str], definitions: Optional[Dict] = None) -> Dict:
    return {"estimand": {"kind": "expression",
                         "program": {"version": 1, "definitions": definitions or {},
                                     "body": body}},
            "model": _obs(*names)}


def _coord(name: str) -> Dict:
    return {"op": "coord", "name": name}


def _mean(name: str) -> Dict:
    return {"op": "expectation", "body": _coord(name), "over": [name], "law": "P"}


#: id -> (specification, modes). ``modes`` are the pipeline modes in which the
#: specification reaches a certificate: ``default`` and/or ``ptd`` (the
#: target-derivative proof).
CORPUS: Dict[str, Tuple[Dict, Tuple[str, ...]]] = {
    "mean": ({"estimand": {"kind": "mean", "of": "Y"}, "model": _obs("Y")},
             ("default", "ptd")),
    "variance": ({"estimand": {"kind": "variance", "of": "Y"}, "model": _obs("Y")},
                 ("default",)),
    "moment": ({"estimand": {"kind": "moment", "of": "Y", "power": 2},
                "model": _obs("Y")}, ("default",)),
    "covariance": ({"estimand": {"kind": "covariance", "of": "Y", "other": "Z"},
                    "model": _obs("Y", "Z")}, ("default",)),
    "ratio_of_means": ({"estimand": {"kind": "ratio_of_means", "numerator": "Y",
                                     "denominator": "Z"}, "model": _obs("Y", "Z")},
                       ("default",)),
    "ratio_of_polynomials": (_poly_ratio(
        [{"coeff": 1, "moments": [{"Y": 1, "W": 1}]},
         {"coeff": -1, "moments": [{"Y": 1}, {"W": 1}]}],
        [{"coeff": 1, "moments": [{"X": 1, "W": 1}]},
         {"coeff": -1, "moments": [{"X": 1}, {"W": 1}]}], ("Y", "X", "W")),
        ("default",)),
    "polynomial_moment": ({"estimand": {"kind": "polynomial_moment", "terms": [
        {"coeff": 1, "moments": [{"W": 1, "Y": 1}]},
        {"coeff": -1, "moments": [{"W": 1}, {"Y": 1}]}]},
        "model": _obs("Y", "W")}, ("default",)),
    "iterated_mean": ({"estimand": {"kind": "iterated_mean", "of": "Y", "given": "Z"},
                       "model": _obs("Y", "Z")}, ("default",)),
    "potential_outcome_mean": ({"estimand": {
        "kind": "potential_outcome_mean", "outcome": "Y", "treatment": "X",
        "covariate": "Z", "level": 1, "treatment_levels": [0, 1]},
        "model": _obs("Y", "X", "Z")}, ("default",)),
    "ate": ({"estimand": {"kind": "ate", "outcome": "Y", "treatment": "X",
                          "covariate": "Z", "levels": [1, 0],
                          "treatment_levels": [0, 1]},
             "model": _obs("Y", "X", "Z")}, ("default", "ptd")),
    "mar_mean": ({"estimand": {"kind": "mar_mean", "outcome": "Y", "indicator": "R",
                               "covariate": "Z", "indicator_levels": [0, 1]},
                  "model": _obs("Y", "R", "Z")}, ("default",)),
    "constant": ({"estimand": {"kind": "constant", "value": 1}, "model": _obs("Y")},
                 ("default",)),
    "mean_span": ({"estimand": {"kind": "mean", "of": "Y"},
                   "model": {"kind": "score_span", "observation": ["Y"],
                             "generator": {"of": "Y"}}}, ("default",)),
    "mean_factorized": ({"estimand": {"kind": "mean", "of": "Y"},
                         "model": {"kind": "factorized",
                                   "observation": ["X", "A", "Y"],
                                   "factors": [
                                       {"of": "X", "given": [], "status": "unrestricted"},
                                       {"of": "A", "given": ["X"], "status": "known"},
                                       {"of": "Y", "given": ["X", "A"],
                                        "status": "unrestricted"}]}}, ("default",)),
    "fixed_reference_selected_mean": ({"estimand": {
        "kind": "fixed_reference_selected_mean", "outcome": "Y", "indicator": "R",
        "covariate": "X", "reference_measure": "counting",
        "reference_law": {"points": [0, 1, 2], "weights": ["1/2", "1/4", "1/4"]}},
        "model": _obs("X", "R", "Y")}, ("default", "ptd")),
    "quantile_equation": ({"estimand": {
        "kind": "estimating_equation", "parameter": "q", "bracket": [-2, 2],
        "score": [{"indicators": [{"of": "Y", "op": "<=", "at": "parameter"}]},
                  {"coeff": "-1/3"}]}, "model": _obs("Y")}, ("default",)),
    "slope_equation": ({"estimand": {
        "kind": "estimating_equation", "parameter": "beta", "bracket": [-5, 5],
        "score": [{"monomial": {"Y": 1, "X": 1}},
                  {"coeff": -1, "parameter_power": 1, "monomial": {"X": 2}}]},
        "model": _obs("Y", "X")}, ("default",)),
    "incremental_propensity_mean": ({"estimand": {
        "kind": "incremental_propensity_mean", "outcome": "Y", "treatment": "A",
        "covariate": "X", "delta": "1"}, "model": _obs("Y", "A", "X")},
        ("default",)),
    "incremental_propensity_longitudinal": ({"estimand": {
        "kind": "incremental_propensity_longitudinal", "outcome": "Y",
        "stages": [["X1", "A1"], ["X2", "A2"]], "delta": "delta"},
        "model": _obs("X1", "A1", "X2", "A2", "Y")}, ("default",)),
    "mtp_mean": ({"estimand": {
        "kind": "modified_treatment_policy_mean", "outcome": "Y", "treatment": "A",
        "covariate": "L", "levels": [0, 1, 2], "covariate_levels": [0, 1],
        "policy": [[0, 0], [1, 1], [2, 1]]}, "model": _obs("Y", "A", "L")},
        ("default",)),
    "mtp_longitudinal": ({"estimand": {
        "kind": "modified_treatment_policy_longitudinal", "outcome": "Y",
        "stages": [["L1", "A1"], ["L2", "A2"]],
        "policy": [[[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 1]],
                   [[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 1]]]},
        "model": _obs("L1", "A1", "L2", "A2", "Y")}, ("default",)),
    "stochastic_mediation": ({"estimand": {
        "kind": "stochastic_mediation_tilt", "outcome": "Y", "treatment": "A",
        "mediator": "Z", "covariate": "W", "epsilon": 2},
        "model": _obs("Y", "A", "Z", "W")}, ("default",)),
    "incremental_propensity_mean_symbolic": ({"estimand": {
        "kind": "incremental_propensity_mean", "outcome": "Y", "treatment": "A",
        "covariate": "X", "delta": "delta"}, "model": _obs("Y", "A", "X")},
        ("default",)),
    "stochastic_mediation_symbolic": ({"estimand": {
        "kind": "stochastic_mediation_tilt", "outcome": "Y", "treatment": "A",
        "mediator": "Z", "covariate": "W", "epsilon": "eps"},
        "model": _obs("Y", "A", "Z", "W")}, ("default",)),
    "transported_mediation": ({"estimand": {
        "kind": "transported_mediation", "population": "S", "covariate": "W",
        "treatment": "A", "intermediate": "Z", "mediator": "M", "outcome": "Y",
        "active": 1, "control": 0}, "model": _obs("S", "W", "A", "Z", "M", "Y")},
        ("default",)),
    "shifted_policy_mean": ({"estimand": {
        "kind": "shifted_policy_mean", "outcome": "Y", "treatment": "A",
        "covariate": "L", "delta": "-1"}, "model": _obs("Y", "A", "L")},
        ("default",)),
    "stochastic_dose_response": ({"estimand": {
        "kind": "stochastic_dose_response", "outcome": "Y", "treatment": "A",
        "covariate": "L"}, "model": _obs("Y", "A", "L")}, ("default",)),
    "cox_score_root": ({"estimand": {
        "kind": "cox_score_root", "time": "T", "event": "Delta", "covariate": "X",
        "parameter": "w"}, "model": _obs("T", "Delta", "X")}, ("default",)),
    "trajectory_policy_value": ({"estimand": {
        "kind": "trajectory_policy_value", "stages": [["S", "A", "R"]],
        "policy": "pi_e", "state_measure": "counting"},
        "model": _obs("S", "A", "R")}, ("default",)),
    "mean_span_projected": ({"estimand": {"kind": "mean", "of": "Y"},
                             "model": {"kind": "score_span", "observation": ["Y", "Z"],
                                       "generator": {"of": "Z"}}}, ("default",)),
    "potential_outcome_mean_arm0": ({"estimand": {
        "kind": "potential_outcome_mean", "outcome": "Y", "treatment": "X",
        "covariate": "Z", "level": 0}, "model": _obs("Y", "X", "Z")},
        ("default",)),
    "smooth_equation": ({"estimand": {
        "kind": "estimating_equation", "parameter": "theta", "bracket": [-5, 5],
        "score": [{"monomial": {"Y": 3}},
                  {"coeff": -3, "parameter_power": 1, "monomial": {"Y": 2}},
                  {"coeff": 3, "parameter_power": 2, "monomial": {"Y": 1}},
                  {"coeff": -1, "parameter_power": 3},
                  {"monomial": {"Y": 1}}, {"coeff": -1, "parameter_power": 1}]},
        "model": _obs("Y")}, ("default",)),
    "optimal_rule_value": ({"estimand": {
        "kind": "optimal_rule_value", "outcome": "Y", "treatment": "R",
        "covariate": "X", "levels": [1, 0],
        "hypotheses": ["unique_argmax_almost_surely"]},
        "model": _obs("X", "R", "Y")}, ("default",)),
    "selected_product": ({"estimand": {"kind": "expression", "program": {
        "version": 1,
        "definitions": dict(
            [("m", {"op": "conditional_expectation", "law": "P", "body": _coord("Y"),
                    "given": ["X", "Z"]})]
            + [(f"arm{a}", {"op": "expectation", "law": "P", "over": ["Z"], "body": {
                "op": "expectation", "law": f"at{a}", "over": ["X"],
                "body": {"op": "ref", "name": "m"}}}) for a in (1, 0)]),
        "laws": {f"at{a}": {"kind": "fixed_finite", "coordinates": ["X"],
                            "support": [[a]], "weights": [1]} for a in (1, 0)},
        "body": {"op": "mul", "args": [{"op": "ref", "name": "arm1"},
                                       {"op": "ref", "name": "arm0"}]}}},
        "model": {"kind": "nonparametric", "observation": ["Y", "X", "Z"],
                  "structured_assumptions": [{"kind": "iid"}, {"kind": "discrete", "of": "Y"},
                                             {"kind": "discrete", "of": "X"},
                                             {"kind": "discrete", "of": "Z"}]}},
        ("default", "ptd")),
    "cdf": ({"estimand": {"kind": "cdf", "of": "Y", "at": "1/2"}, "model": _obs("Y")},
            ("default",)),
    "ratio_partial_covariance": (_poly_ratio(
        [{"coeff": 1, "moments": [{"X": 1, "Y": 1}]},
         {"coeff": -1, "moments": [{"X": 1}, {"Y": 1}]}],
        [{"coeff": 1, "moments": [{"X": 2}]},
         {"coeff": -1, "moments": [{"X": 1}, {"X": 1}]}], ("Y", "X")),
        ("default",)),
    "ratio_squared_correlation": (_poly_ratio(
        [{"coeff": 1, "moments": [{"X": 2, "Y": 2}]},
         {"coeff": -2, "moments": [{"X": 2, "Y": 1}, {"Y": 1}]},
         {"coeff": 1, "moments": [{"X": 2}, {"Y": 2}]}],
        [{"coeff": 1, "moments": [{"X": 2}]}, {"coeff": -1, "moments": [{"X": 1}, {"X": 1}]},
         {"coeff": 1, "moments": [{"Y": 2}]}, {"coeff": -1, "moments": [{"Y": 1}, {"Y": 1}]}],
        ("Y", "X")), ("default",)),
    "expression_mean_squared": (_expr(
        {"op": "pow", "base": _mean("Y"), "power": 2}, ("Y",)),
        ("default", "ptd")),
    "expression_definitions": (_expr(
        {"op": "sub", "args": [
            {"op": "expectation", "body": {"op": "mul", "args": [_coord("Y"), _coord("Z")]},
             "over": ["Y", "Z"], "law": "P"},
            {"op": "mul", "args": [{"op": "ref", "name": "my"}, {"op": "ref", "name": "mz"}]}]},
        ("Y", "Z"), {"my": _mean("Y"), "mz": _mean("Z")}), ("default",)),
    "expression_difference": (_expr(
        {"op": "add", "args": [
            _mean("Y"), {"op": "mul", "args": [{"op": "const", "value": "-1"},
                                                _mean("Z")]}]},
        ("Y", "Z")), ("default",)),
}


#: Cases whose derivation fixes some coordinate names (the density heads of the
#: selected-mean source are ``f_X_R`` whatever the coordinates are called): only the
#: listed coordinates can be renamed.
FIXED_NAMES: Dict[str, Tuple[str, ...]] = {
    "fixed_reference_selected_mean": ("X", "R"),
}


def roles_of(case: str) -> List[str]:
    """The names of corpus case ``case`` that may be renamed."""
    spec, _modes = CORPUS[case]
    return [n for n in role_names(spec) if n not in FIXED_NAMES.get(case, ())]


def role_names(spec: Dict) -> List[str]:
    """The user-chosen names of a corpus specification, in declaration order."""
    names: List[str] = list(spec["model"]["observation"])
    est = spec["estimand"]
    for key in ("parameter", "delta", "epsilon"):
        v = est.get(key)
        if isinstance(v, str) and re.fullmatch(r"[A-Za-z_]\w*", v) and v not in names:
            names.append(v)
    return names


def _token_sub(text: str, mapping: Dict[str, str]) -> str:
    if not mapping:
        return text
    pat = re.compile(r"(?<![\w.])(" + "|".join(sorted(map(re.escape, mapping), key=len,
                                                   reverse=True)) + r")(?![\w])")
    return pat.sub(lambda m: mapping[m.group(1)], text)


def rename_spec(spec: Dict, mapping: Dict[str, str]) -> Dict:
    """``spec`` with every name in ``mapping`` renamed (see the module docstring)."""

    def walk(x, key=None):
        if isinstance(x, dict):
            names_as_keys = key in ("moments", "monomial")
            return {(mapping.get(k, k) if names_as_keys else k): walk(v, k)
                    for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v, key) for v in x]
        if isinstance(x, str) and key not in ("law", "kind", "op"):
            return mapping.get(x, x)
        return x

    return walk(copy.deepcopy(spec))


# --------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------

def _ir_names(node) -> set:
    """Names of the coordinates, nuisances and parameters an IR node mentions."""
    from autoeif.ir import Nuisance, Obs, ScalarParam

    out, stack = set(), [node]
    while stack:
        n = stack.pop()
        if isinstance(n, (Obs, Nuisance, ScalarParam)):
            out.add(n.name)
        stack.extend(n.children())
    return out


def _route_classes():
    import importlib
    import pkgutil

    import autoeif.formal as formal_package
    from autoeif.formal import routes as R

    for mod in pkgutil.iter_modules(formal_package.__path__):
        if mod.name.endswith("_codegen") or mod.name == "density_functional":
            importlib.import_module(f"autoeif.formal.{mod.name}")

    seen, stack = [], [R.Route]
    while stack:
        c = stack.pop()
        for s in c.__subclasses__():
            if s not in seen:
                seen.append(s)
                stack.append(s)
    return seen


class _Stop(RuntimeError):
    pass


def generated_sources(spec_dict: Dict, mode: str = "default") -> List[Tuple[str, str, object]]:
    """``(route name, certificate source, artifact)`` for every artifact the
    pipeline generates for the specification; Lean is not run."""
    from autoeif import pipeline
    from autoeif.formal.requirement import lean_requirement_waived
    from autoeif.spec import ProblemSpec

    captured: List[Tuple[str, str, object]] = []
    ir_names: set = set()
    patched: List[Tuple[type, str, object]] = []

    def wrap(cls, meth):
        orig = cls.__dict__[meth]

        def inner(self, *a, **k):
            art = orig(self, *a, **k)
            captured.append((self.name, art.source, art))
            for arg in a:
                if hasattr(arg, "children"):
                    ir_names.update(_ir_names(arg))
            return art
        patched.append((cls, meth, orig))
        setattr(cls, meth, inner)

    for cls in _route_classes():
        for meth in ("generate", "generate_with_derivative"):
            if meth in cls.__dict__:
                wrap(cls, meth)

    def stop(*a, **k):
        raise _Stop("lean stub")

    orig_check = pipeline.check_artifact
    pipeline.check_artifact = stop
    try:
        spec = ProblemSpec.from_dict(copy.deepcopy(spec_dict))
        spec.validate()
        kw = dict(artifact_dir=tempfile.mkdtemp(), skip_continuous=True)
        if mode == "ptd":
            kw["prove_target_derivative"] = True
        reached_lean = False
        with lean_requirement_waived():
            try:
                pipeline.run(spec, **kw)
            except _Stop:
                reached_lean = True
    finally:
        pipeline.check_artifact = orig_check
        for cls, meth, orig in reversed(patched):
            setattr(cls, meth, orig)
    generated_sources.last_ir_names = frozenset(ir_names)  # type: ignore[attr-defined]
    #: Whether the run got as far as handing the certificate to Lean: past the
    #: route's own contract, the artifact/contract comparison and every other check.
    generated_sources.reached_lean = reached_lean  # type: ignore[attr-defined]
    return captured


# --------------------------------------------------------------------------
# Texts
# --------------------------------------------------------------------------

def without_prelude(source: str, artifact) -> str:
    """The certificate text with the verbatim inlined preludes cut out (generated
    helpers stay: the route's own text)."""
    data = source.encode("utf-8")
    cuts = sorted((p.offset, p.offset + p.length) for p in artifact.prelude_pins
                  if p.transform != GENERATED_HELPER)
    out, pos = [], 0
    for lo, hi in cuts:
        out.append(data[pos:lo])
        pos = hi
    out.append(data[pos:])
    return b"\n".join(out).decode("utf-8")


def strip_comments(text: str) -> str:
    """``text`` without Lean comments (block, doc and line)."""
    text = re.sub(r"/-.*?-/", " ", text, flags=re.S)
    return re.sub(r"--[^\n]*", " ", text)


_LABEL = re.compile(r"\(\s*[A-Za-z_][\w']*\s*:=")


def body_text(source: str, artifact) -> str:
    """The generated, non-comment part of a certificate, named-argument labels
    removed (``(p := 2)`` names an argument; it binds nothing)."""
    return _LABEL.sub("(", strip_comments(without_prelude(source, artifact)))


# --------------------------------------------------------------------------
# The consistency oracle
# --------------------------------------------------------------------------

#: Appended to a name to make a stand-in that no certificate uses itself and that
#: sorts where the name does.
STAND_IN_SUFFIX = "_zz"


def spelling_difference(case: str, mode: str, role: str, name: str) -> Optional[str]:
    """``None`` when the certificate generated with ``name`` for the coordinate
    ``role`` of the corpus case is, up to comments, the certificate generated with a
    stand-in name in which the stand-in is replaced by ``lean_name(name)``; else
    the first differing lines.

    The stand-in is not used by any certificate, so its text is the clash-free
    reference; equality says every place that spells the name does so by the one
    mapping.
    """
    import difflib
    from unittest import mock

    from autoeif.formal import lean_names

    spec, _modes = CORPUS[case]
    stand_in = name + STAND_IN_SUFFIX
    # ``name`` is treated as reserved whatever the measured data say, so the check
    # covers every place that spells a name, not only known clashes.
    real = lean_names.is_reserved
    with mock.patch.object(lean_names, "is_reserved",
                           lambda n, route=None: n == name or real(n, route)):
        direct = generated_sources(rename_spec(spec, {role: name}), mode)
        direct_reached = generated_sources.reached_lean
    reference = generated_sources(rename_spec(spec, {role: stand_in}), mode)
    if direct_reached != generated_sources.reached_lean:
        return (f"the run with {name!r} reaches Lean: {direct_reached}; with the stand-in: "
                f"{generated_sources.reached_lean} (a check between generation and Lean refused)")
    if [r for r, _, _ in direct] != [r for r, _, _ in reference]:
        return f"routes differ: {[r for r, _, _ in direct]} vs {[r for r, _, _ in reference]}"
    for (route, got, _), (_r, ref, _a) in zip(direct, reference):
        # A route that spells every user name ``obs_<name>`` (see ``lean_names``)
        # needs no map: its stand-in is already clash-free.
        prefixed = ("obs_" + stand_in) in ref
        spelled = name if prefixed else name + lean_names.RENAME_SUFFIX
        want = strip_comments(ref).replace(stand_in, spelled)
        have = strip_comments(got)
        if want != have:
            diff = [ln for ln in difflib.unified_diff(
                want.splitlines(), have.splitlines(), "expected", "generated", n=0, lineterm="")]
            return f"{route}: " + "\n".join(diff[:14])
    return None


# --------------------------------------------------------------------------
# A structural check that needs no Lean
# --------------------------------------------------------------------------

#: Natural coordinate names: every capital and lower-case letter, Greek names
#: spelled in ASCII, the names the certificates use themselves (``P``, ``Q``, ``T``,
#: ``M``, ``s``, ``t``, ``h``, ``hh``, ``hk0``, ``hden``) and the names a user is
#: likely to pick.
NATURAL_NAMES: Tuple[str, ...] = (
    tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + tuple("abcdefghijklmnopqrstuvwxyz") + (
        "hh", "hk0", "hk1", "hden", "hM", "hb", "hs", "hg", "hint", "e1", "d0", "g1",
        "psi", "phi", "mu", "nu", "tau", "rho", "theta", "alpha", "beta", "gamma",
        "delta", "eps", "lambda", "sigma", "omega", "Omega", "pi", "mu0", "mu1", "m0",
        "pi0", "X1", "Y2", "L1", "A2", "Z3", "dose", "age", "time", "income", "weight",
        "candidate", "deriv", "hRepr", "psiFun", "Measure", "MemLp", "affinePath",
        "linint0", "jac_0", "at", "to", "from", "end", "using", "exists", "fun",
        "P_c", "Q_c", "obs_Y"))

#: Names that commonly clash with generated Lean identifiers.
FAILED_NAMES: Tuple[str, ...] = ("P", "Q", "T", "M", "t", "h", "hh", "hk0", "hden")

_HEADER = re.compile(r"^(?:noncomputable\s+)?(?:theorem|def|lemma)\s+(\S+)", re.M)
_OPEN, _CLOSE = "({[⦃", ")}]⦄"


def _telescope(header: str) -> List[List[str]]:
    """The binder groups ``(a b : T)`` / ``{a : T}`` / ``[a : T]`` that a declaration
    opens with, up to the colon (or ``:=``) of its result type."""
    groups: List[List[str]] = []
    depth, start, i = 0, -1, 0
    while i < len(header):
        c = header[i]
        if depth == 0 and c == ":":
            break
        if c in _OPEN:
            if depth == 0:
                start = i + 1
            depth += 1
        elif c in _CLOSE:
            depth -= 1
            if depth == 0 and start >= 0:
                body = header[start:i]
                names, sep, _type = body.partition(" : ")
                if sep and all(re.fullmatch(r"[A-Za-z_][\w']*", n) for n in names.split()):
                    groups.append(names.split())
        i += 1
    return groups


def binder_collisions(text: str) -> List[str]:
    """Names bound twice in the binder telescope of one declaration of ``text``.

    A name in two groups of one telescope is a clash, which Lean reports (when it
    reports anything) as a type mismatch far from the cause. Comments are ignored.
    """
    text = strip_comments(text)
    found = list(_HEADER.finditer(text))
    out: List[str] = []
    for m, nxt in zip(found, found[1:] + [None]):
        header = text[m.end(): nxt.start() if nxt else len(text)].split(":=", 1)[0]
        seen: Dict[str, int] = {}
        for group in _telescope(header):
            for n in group:
                seen[n] = seen.get(n, 0) + 1
        out += sorted(n for n, k in seen.items() if k > 1 and n not in ("_",))
    return out


# --------------------------------------------------------------------------
# What a generator uses itself
# --------------------------------------------------------------------------

def measured_identifiers(case: str, mode: str) -> Dict[str, Dict[str, List[str]]]:
    """The identifiers of the certificates of ``case`` in ``mode``, per route, measured
    with placeholders for the user's names: ``routes`` (every identifier of the
    generated text outside the inlined preludes, comments and named-argument labels,
    except the placeholders, the identifiers made from them (``h`` + a coordinate), the
    names printed for nuisance functions and parameters and the names the derivation
    fixes) and ``functions`` (those printed names)."""
    from unittest import mock

    from autoeif.formal.lean_codegen import CoordMap
    from autoeif.formal.lean_names import identifier_tokens

    spec, _modes = CORPUS[case]
    names = roles_of(case)
    placeholder = {n: f"zq{chr(97 + i)}" for i, n in enumerate(names)}
    fixed = set(role_names(spec)) - set(names)
    printed: set = set()
    real_nuisance, real_param = CoordMap.render_nuisance, CoordMap.render_param

    def log_nuisance(self, name, *a, **k):
        printed.add(name)
        return real_nuisance(self, name, *a, **k)

    def log_param(self, name, *a, **k):
        printed.add(name)
        return real_param(self, name, *a, **k)

    with mock.patch.object(CoordMap, "render_nuisance", log_nuisance), \
            mock.patch.object(CoordMap, "render_param", log_param):
        arts = generated_sources(rename_spec(spec, placeholder), mode)
    # The names a generator gives its own nuisance functions and parameters are the
    # generator's, are not reserved (they are what the text means by them) and are kept
    # apart from coordinates.
    printed -= set(placeholder.values())
    own = set(placeholder.values()) | set(generated_sources.last_ir_names) | fixed | printed
    per: Dict[str, set] = {}
    for route, source, artifact in arts:
        per.setdefault(route, set()).update(identifier_tokens(body_text(source, artifact)))
    marks = tuple(placeholder.values())
    return {"routes": {r: sorted(n for n in t - own if not any(m in n for m in marks))
                       for r, t in per.items()},
            "functions": {r: sorted(printed) for r in per}}
