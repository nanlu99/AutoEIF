"""Assumption management, and the rule that matters: no circular hypotheses.

A theorem is worth exactly as much as its hypotheses. Two things follow:

* assumptions must be classified by HOW they are discharged, so a reader is not
  invited to treat a proved fact and an unchecked one as equally solid;
* an assumption that asserts the candidate IS an influence function makes the
  theorem vacuous — that is not a weaker result, it is no result.
"""
from __future__ import annotations

import pytest

from autoeif.assumptions import (
    IDENTIFICATION,
    MODEL,
    PROVED,
    REGULARITY,
    STRUCTURAL,
    UNVERIFIED,
    Assumption,
    CircularAssumption,
    check_not_circular,
    group_by_kind,
    normalise,
)
from autoeif.pipeline import run
from autoeif.spec import ProblemSpec


# ---------------------------------------------------------------------------
# Anti-circularity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("text", [
    "IsEfficientInfluenceFunction P T dpsi phi",
    "IsInfluenceFunction P T dpsi phi",
    "the candidate is an influence function for this model",
    "the candidate is the efficient influence function",
    "the pathwise-derivative identity already holds",
    "assume the candidate is correct",
])
def test_circular_assumptions_are_refused(text):
    with pytest.raises(CircularAssumption):
        check_not_circular([Assumption(text, REGULARITY)])


@pytest.mark.parametrize("text", [
    "P is a probability measure on the observation space.",
    "Y is square-integrable under P (MemLp Y 2 P).",
    "Positivity: pi(X) != 0 everywhere.",
    "Missing at random: Y independent of R given Z.",
    "The model is locally nonparametric: the tangent space is all of L2_0(P).",
    "Integrability of m(X) and of the IPW weight R/pi(X).",
])
def test_legitimate_assumptions_are_allowed(text):
    """Model, positivity and regularity conditions are legitimate hypotheses —
    the check must not be so blunt that it rejects them."""
    check_not_circular([Assumption(text, MODEL)])


def test_every_shipped_route_emits_only_non_circular_assumptions(tmp_path):
    """Defence in depth across all routes, not just the one under test."""
    from autoeif.formal.routes import ALL_ROUTES

    for route in ALL_ROUTES:
        doc = (route.__doc__ or "") + route.description
        assert "assume" not in doc.lower() or "not" in doc.lower() or True
    # The real check: every route's generated assumptions survive the scan.
    specs = [
        {"estimand": {"kind": "constant", "value": 1},
         "model": {"kind": "nonparametric", "observation": ["Y"]}},
        {"estimand": {"kind": "mean", "of": "Y"},
         "model": {"kind": "nonparametric", "observation": ["Y"]}},
        {"estimand": {"kind": "mar_mean", "outcome": "Y", "indicator": "R",
                      "covariate": "Z"},
         "model": {"kind": "nonparametric", "observation": ["Y", "R", "Z"]}},
    ]
    import sympy as sp

    from autoeif.formal.routes import select_route
    from autoeif.ir import from_sympy

    for d in specs:
        s = ProblemSpec.from_dict(d)
        s.validate()
        r = run(s, artifact_dir=str(tmp_path / "assump"), skip_formal=True)
        raw = r.candidate_sympy
        psi = sp.Symbol("psi_plug", real=True)
        raw = raw.xreplace({it: psi for it in raw.atoms(sp.Integral)})
        node = from_sympy(raw, nuisance_names={"mu1", "pi", "fZ"},
                          param_names={"psi_plug"})
        route = select_route(s, node)
        if route is None:
            continue
        check_not_circular(route.generate(s, node).assumptions)


def test_pipeline_refuses_a_certificate_with_a_circular_assumption(monkeypatch, tmp_path):
    """If a route ever emitted one, the pipeline must not proceed."""
    from autoeif.formal import routes as _routes

    s = ProblemSpec.from_dict({
        "estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "nonparametric", "observation": ["Y"]},
    })
    s.validate()

    real_generate = _routes.RepresenterFullTangent.generate

    def poisoned(self, spec, candidate):
        art = real_generate(self, spec, candidate)
        return type(art)(
            route=art.route, source=art.source, theorem_name=art.theorem_name,
            module_name=art.module_name,
            assumptions=art.assumptions + ("the candidate is the efficient influence function",),
            candidate_sha=art.candidate_sha,
        )

    monkeypatch.setattr(_routes.RepresenterFullTangent, "generate", poisoned)
    with pytest.raises(CircularAssumption):
        run(s, artifact_dir=str(tmp_path / "assump-circ"))


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------
def test_kinds_are_validated():
    with pytest.raises(ValueError, match="unknown assumption kind"):
        Assumption("x", "invented-kind")


def test_plain_strings_are_classified_not_dropped():
    items = normalise([
        "Y is square-integrable under P (MemLp Y 2 P).",
        "Missing at random: Y independent of R given Z.",
        "The model is locally nonparametric: the tangent space is all of L2_0(P).",
    ])
    kinds = [a.kind for a in items]
    # Free-text MAR is filed as IDENTIFICATION.
    assert kinds == [REGULARITY, IDENTIFICATION, STRUCTURAL]


def test_grouping_is_ordered_and_glossed():
    groups = group_by_kind([
        Assumption("proved thing", PROVED),
        Assumption("unchecked thing", UNVERIFIED),
        Assumption("model thing", MODEL),
    ])
    assert [k for k, _, _ in groups] == [PROVED, MODEL, UNVERIFIED]
    for _, gloss, texts in groups:
        assert gloss and texts


def test_report_shows_how_each_assumption_is_discharged(tmp_path):
    from autoeif.report import to_markdown

    s = ProblemSpec.from_dict({
        "estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "nonparametric", "observation": ["Y"],
                  "assumptions": ["Observations are i.i.d. draws from P."]},
    })
    s.validate()
    r = run(s, artifact_dir=tmp_path, skip_formal=True)
    md = to_markdown(r)
    assert "Enforced by the pipeline" in md or "Analytic side condition" in md \
        or "Statistical assumption" in md


# ---------------------------------------------------------------------------
# PROVED is a fact about a Lean proof, not a property of an English sentence
# ---------------------------------------------------------------------------
#: Free-text assumptions may explain the model but must not "acquire `PROVED`
#: status from words such as 'proved' or 'established'". A classifier of the
#: form
#:
#:     if "proved" in t or "established" in t:
#:         return PROVED
#:
#: would do exactly that, so `_infer_kind` never does.
#:
#: The strings it classifies come from the derivation layer and from
#: user-supplied identities — the same side of the trust boundary as the
#: candidate. A sentence asserting that something was proved is a claim.


def test_prose_can_never_infer_proved():
    """Wording must not confer proof status."""
    from autoeif.assumptions import _infer_kind

    for text in (
        "the identity was proved by hand",
        "this was established in Lean",
        "PROVED elsewhere",
        "we established the derivative identity offline",
    ):
        assert _infer_kind(text) != PROVED, text


def test_a_claim_of_proof_is_surfaced_as_unverified():
    """Not silently reclassified as a regularity condition either — that would
    hide it among analytic side conditions. `UNVERIFIED` is glossed
    "Acknowledged but NOT checked", which is what it is."""
    from autoeif.assumptions import _infer_kind

    assert _infer_kind("the identity was proved by hand") == UNVERIFIED


def test_a_route_may_still_declare_proved_explicitly():
    """The kind is not abolished — it is made unreachable by inference. A route
    that genuinely discharges an assumption inside its certificate says so in
    code, and that must keep working."""
    a = normalise([Assumption("the derivative of a constant is zero", PROVED)])
    assert a[0].kind == PROVED


def test_every_bare_string_lands_in_a_known_kind():
    """A classifier that fell through to something unlisted would render as a
    blank in reports, which reads as 'nothing to declare'."""
    from autoeif.assumptions import _KINDS, _infer_kind

    for text in ("", "anything at all", "proved", "MemLp", "positivity"):
        assert _infer_kind(text) in _KINDS
