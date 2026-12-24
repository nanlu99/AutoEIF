"""Membership evaluated on a SUBSET of the reference laws (or on one
caller law) is not proof of membership in T; the unprojected nonparametric IF must
not be released as established.

Model: X -> A -> Y with p(A|X) known.  For Psi = E[Y] the EIF in the model is
    (Y - E[Y|X,A]) + (E[Y|X] - E[Y])
(closed form, evaluated here with Fractions on a generic law).
"""
import itertools
import tempfile
from fractions import Fraction as F

from autoeif import pipeline
from autoeif.numeric import DiscreteLaw, eval_ir
from autoeif.spec import ProblemSpec


def _fac(of, given, st="unrestricted"):
    return {"of": of, "given": given, "status": st}


def _c(n):
    return {"op": "coord", "name": n}


_MODEL = {"kind": "factorized", "observation": ["X", "A", "Y"],
          "factors": [_fac("X", []), _fac("A", ["X"], "known"), _fac("Y", ["X", "A"])]}
_PTS = tuple(itertools.product([0, 1], [0, 1], [0, 1, 2]))


def _generic_law():
    px = {0: F(1, 3), 1: F(2, 3)}
    pa = {(0, 0): F(1, 4), (0, 1): F(3, 4), (1, 0): F(2, 5), (1, 1): F(3, 5)}
    py = {(0, 0): (F(1, 2), F(1, 4), F(1, 4)), (0, 1): (F(1, 5), F(1, 5), F(3, 5)),
          (1, 0): (F(1, 6), F(1, 3), F(1, 2)), (1, 1): (F(3, 10), F(3, 10), F(2, 5))}
    probs = tuple(px[x] * pa[(x, a)] * py[(x, a)][y] for x, a, y in _PTS)
    return DiscreteLaw(("X", "A", "Y"), _PTS, probs, "generic")


def _assert_is_eif_of_mean_y(r):
    law = _generic_law()
    ey = sum(p * y for (x, a, y), p in zip(_PTS, law.probs))

    def cond(keys):
        out = {}
        for pt, p in zip(_PTS, law.probs):
            k = tuple(pt[i] for i in keys)
            n, d = out.get(k, (F(0), F(0)))
            out[k] = (n + p * pt[2], d + p)
        return {k: n / d for k, (n, d) in out.items()}

    exa, ex = cond((0, 1)), cond((0,))
    memo = {}
    for (x, a, y) in _PTS:
        truth = (y - exa[(x, a)]) + (ex[(x,)] - ey)
        got = eval_ir(r.candidate_node, {"X": x, "A": a, "Y": y}, law,
                      {"psi_plug": ey}, cache=memo)
        assert got == truth


def _run(estimand, **kw):
    spec = ProblemSpec.from_dict({"estimand": estimand, "model": _MODEL})
    spec.validate()
    return pipeline.run(spec, artifact_dir=tempfile.mkdtemp(), skip_formal=True,
                        skip_continuous=True, **kw)


def test_f1a_single_user_law_does_not_skip_projection():
    prog = {"version": 1, "definitions": {}, "body": {
        "op": "expectation", "law": "P", "over": ["Y"], "body": _c("Y")}}
    uniform = DiscreteLaw(("X", "A", "Y"), _PTS, tuple(F(1, len(_PTS)) for _ in _PTS), "u")
    r = _run({"kind": "expression", "program": prog}, laws=[uniform])
    assert r.eif_established
    _assert_is_eif_of_mean_y(r)


def test_f1b_skipped_default_laws_are_not_proof_of_membership():
    # Psi undefined on two of the three default laws; decided on one law alone.
    from autoeif.numeric import default_laws

    probe = ProblemSpec.from_dict({"estimand": {"kind": "mean", "of": "Y"}, "model": _MODEL})
    means = {l.label: sum(p * pt[0] for pt, p in zip(l.support, l.probs))
             for l in default_laws(probe)}
    ex = {"op": "expectation", "law": "P", "over": ["X"], "body": _c("X")}
    ey = {"op": "expectation", "law": "P", "over": ["Y"], "body": _c("Y")}

    def k(v):
        return {"op": "const", "value": str(v)}

    den = {"op": "mul", "args": [{"op": "sub", "args": [ex, k(means["skewed"])]},
                                 {"op": "sub", "args": [ex, k(means["near-degenerate"])]}]}
    prog = {"version": 1, "definitions": {}, "body": {"op": "div", "args": [ey, den]}}
    r = _run({"kind": "expression", "program": prog})
    assert not (r.eif_established and not r.projected_from_ir)
    assert r.tangent.membership != "IN_TANGENT"


def test_f1c_estimating_equation_tight_bracket():
    est = {"kind": "estimating_equation", "parameter": "th",
           "bracket": ["99/100", "101/100"],
           "score": [{"monomial": {"Y": 1}}, {"coeff": -1, "parameter_power": 1}]}
    r = _run(est)
    assert not (r.eif_established and not r.projected_from_ir)
    assert r.tangent.membership != "IN_TANGENT"
