"""A release decision must not rest on membership in T that holds
only at special laws, and a declared restricted model must not be silently ignored.

Oracle: the closed-form EIF of Psi = E[A W] on the model W independent of A,
    phi = W E[A] + A E[W] - 2 E[A] E[W],
evaluated by plain Fractions (no autoeif code path under test).
"""
import itertools
import tempfile
from fractions import Fraction as F

import pytest

from autoeif import pipeline
from autoeif.numeric import DiscreteLaw, eval_ir
from autoeif.spec import ProblemSpec


def _coord(n):
    return {"op": "coord", "name": n}


_PROGRAM = {"version": 1, "definitions": {}, "body": {
    "op": "expectation", "law": "P", "over": ["W", "A"],
    "body": {"op": "mul", "args": [_coord("A"), _coord("W")]}}}
_MODEL = {"kind": "factorized", "observation": ["W", "A"],
          "conditional_independence": "declared",
          "factors": [{"of": "W", "given": [], "status": "unrestricted"},
                      {"of": "A", "given": [], "status": "unrestricted"}]}
_GRID = list(itertools.product((F(0), F(1), F(2)), repeat=2))


def _prod_law(pw, pa, label):
    return DiscreteLaw(("W", "A"), tuple(_GRID),
                       tuple(pw[int(w)] * pa[int(a)] for w, a in _GRID), label)


@pytest.mark.parametrize("pw", [[F(0), F(1), F(0)], [F(1, 2), F(1, 2), F(0)]])
def test_caller_laws_do_not_prove_tangent_membership(pw):
    spec = ProblemSpec.from_dict({"estimand": {"kind": "expression", "program": _PROGRAM},
                                  "model": _MODEL})
    spec.validate()
    special = _prod_law(pw, [F(1, 5), F(2, 5), F(2, 5)], "special")
    r = pipeline.run(spec, laws=[special], artifact_dir=tempfile.mkdtemp(),
                     skip_formal=True, skip_continuous=True)
    # Whatever is released as established must be the EIF at a GENERIC law of the model.
    if not r.eif_established or r.candidate_node is None:
        return
    pwg, pag = [F(1, 6), F(1, 3), F(1, 2)], [F(2, 5), F(1, 5), F(2, 5)]
    generic = _prod_law(pwg, pag, "generic")
    ew = sum(w * pwg[int(w)] for w in (0, 1, 2))
    ea = sum(a * pag[int(a)] for a in (0, 1, 2))
    psi = ew * ea
    memo = {}
    for w, a in _GRID:
        got = eval_ir(r.candidate_node, {"W": w, "A": a}, generic, {"psi_plug": psi}, cache=memo)
        assert got == w * ea + a * ew - 2 * psi


def test_derive_restricted_declaration_is_not_claimed_unobstructed():
    from autoeif import RV, E, Estimand, derive, derive_report
    from autoeif import DSLModelDeclaration as M
    from autoeif import DSLVariable as V

    w = RV("W", continuous=False)
    a = RV("A", continuous=False)
    est = Estimand(E(w.symbol() * a.symbol()))
    m = M((V("W", False), V("A", False)), "W independent of A", tangent="restricted")
    res = derive(est, model=m)
    # the raw candidate is the nonparametric IF, which differs from the EIF of the
    # declared model (closed form above), so it must not be claimed unobstructed
    assert res.eif_claim != "NO_OBSTRUCTION_FOUND"
    assert any("restricted" in c.lower() for c in res.open_conditions)
    from autoeif import DSLReproduction as R

    def build():
        w2 = RV("W", continuous=False)
        a2 = RV("A", continuous=False)
        return Estimand(E(w2.symbol() * a2.symbol()))

    payload = derive_report(build, model=m, reproduction=R(("python", "x.py"), ".")).to_dict()
    assert payload["eif_claim"] != "NO_OBSTRUCTION_FOUND"
