"""User-derived names in the generators that use ``Reservations`` are ALWAYS prefixed.

A coordinate or parameter spelled like a Lean token -- ``using``, ``forall``,
``haveI``, ``to`` -- is not captured by the hand-kept keyword list, which can
miss it; left as it is, the certificate fails to PARSE (``unexpected token ...;
expected '_' or identifier``, measured on the pinned toolchain), with a failure
reason that blamed the candidate. Every generator that uses
:class:`autoeif.formal.lean_names.Reservations` spells every user name
``obs_<name>``; no keyword or token starts with ``obs_``.
The end-to-end Lean check is ``test_stochastic_dose_response.py``'s
``test_the_certificate_verifies_bound[lean_keyword_using]``.
"""
from __future__ import annotations

import pytest

from autoeif.formal import (
    cox_codegen,
    cox_score_operator_codegen,
    shifted_policy_codegen,
    stochastic_dose_codegen,
    transported_mediation_codegen,
)
from autoeif.formal.lean_names import Reservations, identifier_tokens
from autoeif.spec import ProblemSpec

#: Tokens that fail as a binder on the pinned toolchain; a hand-kept
#: keyword list can miss them.
CAPTURING = ("using", "forall", "exists", "extends", "generalizing", "says", "renaming",
             "hiding", "scoped", "termination_by", "decreasing_by", "nonrec", "haveI",
             "letI", "elab", "alias", "initialize", "to")


def _spec(estimand, observation):
    s = ProblemSpec.from_dict({"estimand": estimand,
                               "model": {"kind": "nonparametric",
                                         "observation": list(observation)}})
    s.validate()
    return s


def _e08(roles):
    y, a, lv = roles
    return _spec({"kind": "stochastic_dose_response", "outcome": y, "treatment": a,
                  "covariate": lv}, roles)


def _e06(roles, delta="delta"):
    y, a, lv = roles
    return _spec({"kind": "shifted_policy_mean", "outcome": y, "treatment": a,
                  "covariate": lv, "delta": delta}, roles)


def _c01(roles, parameter="w"):
    t, d, x = roles
    return _spec({"kind": "cox_score_root", "time": t, "event": d, "covariate": x,
                  "parameter": parameter}, roles)


def _c02(roles, parameter="theta"):
    """C02's kind goes with van der Vaart's Cox model and no other."""
    t, d, x = roles
    s = ProblemSpec.from_dict({"estimand": {"kind": "cox_ph_score_operator", "time": t,
                                            "event": d, "covariate": x,
                                            "parameter": parameter},
                               "model": {"kind": "cox_proportional_hazards",
                                         "observation": list(roles)}})
    s.validate()
    return s


def _e04(roles):
    keys = ("population", "covariate", "treatment", "intermediate", "mediator", "outcome")
    return _spec({"kind": "transported_mediation", **dict(zip(keys, roles)),
                  "active": 1, "control": 0}, roles)


#: route module, default role names, the spec builder, and the Lean key of each role.
ROUTES = {
    "E08": (stochastic_dose_codegen, ("Y", "A", "L"), _e08, ("y", "a", "l")),
    "E06": (shifted_policy_codegen, ("Y", "A", "L"), _e06, ("y", "a", "l")),
    "C01": (cox_codegen, ("T", "Delta", "X"), _c01, ("t", "d", "x")),
    "C02": (cox_score_operator_codegen, ("Y", "Delta", "Z"), _c02, ("t", "d", "x")),
    "E04": (transported_mediation_codegen, ("S", "W", "A", "Z", "M", "Y"), _e04,
            ("s", "w", "a", "z", "m", "y")),
}


def _rendered(mod, spec) -> str:
    """The certificate text that needs no candidate: the declared statement and the
    representer and derivative binding equations."""
    if mod is cox_score_operator_codegen:
        # No representer on the score-operator route: the derivative binding is the
        # theta-score and the score operator rendered from the estimand; the operator
        # applied to a direction stands in for the candidate (it mentions every
        # coordinate and the parameter), as in the generator's own placeholder text.
        score, apply = mod.estimand_objects(spec)
        return "\n".join((mod.expected_type(spec),
                          *mod.bindings(spec, apply, score=score, apply_ir=apply)))
    return "\n".join((mod.expected_type(spec), mod.hrepr_binding(spec),
                      mod.deriv_binding(spec)))


def _variants(route, tok):
    """Specs with ``tok`` in each role in turn (and as the parameter or the shift)."""
    mod, roles, build, keys = ROUTES[route]
    for i, key in enumerate(keys):
        named = tuple(tok if j == i else r for j, r in enumerate(roles))
        yield f"role {key}", build(named), lambda n, _k=key: n["lean"][_k]
    if route == "C01":
        yield "parameter", _c01(roles, parameter=tok), lambda n: n["W"]
    if route == "C02":
        yield "parameter", _c02(roles, parameter=tok), lambda n: n["TH"]
    if route == "E06":
        yield "shift", _e06(roles, delta=tok), lambda n: n["D"]


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_every_user_name_is_prefixed_so_no_lean_token_captures_it(route):
    mod = ROUTES[route][0]
    generator = identifier_tokens(mod._placeholder_text())
    for tok in CAPTURING:
        for where, spec, lean_of in _variants(route, tok):
            n = mod.names(spec)
            assert lean_of(n) == f"obs_{tok}", (route, tok, where, lean_of(n))
            assert mod.name_clash(spec) is None, (route, tok, where)
            ids = identifier_tokens(_rendered(mod, spec))
            assert f"obs_{tok}" in ids, (route, tok, where)
            if tok not in generator:
                # never bare in the certificate, beyond the generator's own text
                assert tok not in ids, (route, tok, where)


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_every_name_is_prefixed_even_when_nothing_reserves_it(route):
    """Ordinary names are prefixed too: capture-freedom does not depend on knowing
    which names are tokens."""
    mod, roles, build, keys = ROUTES[route]
    n = mod.names(build(roles))
    assert all(n["lean"][k] == f"obs_{r}" for k, r in zip(keys, roles)), n["lean"]


def test_a_reserved_obs_spelling_is_prefixed_again():
    """``obs_<name>`` is prefixed again while the generator itself uses it."""
    names = Reservations(lambda: "theorem obs_x (y : Nat) : y = y := rfl",
                         placeholders=("y",))
    assert names.spell("x") == "obs_obs_x"
    assert names.spell("y") == "obs_y"
    assert names.spell("theorem") == "obs_theorem"
