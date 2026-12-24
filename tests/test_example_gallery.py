"""Examples and documentation must be executable, not decorative.

Three separate failure modes are covered:

1. an example spec that no longer parses or no longer runs;
2. a gallery page advertising a verdict the pipeline no longer produces;
3. a documentation link pointing at a file that does not exist.

The third sounds trivial and is not: the README is the first thing a
statistician reads, so a broken link there is the first defect a user meets.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.pipeline import Verdict, run
from autoeif.spec import ProblemSpec

REPO = Path(__file__).resolve().parents[1]
SPEC_DIR = REPO / "examples" / "specs"
GALLERY = REPO / "docs" / "example-outputs.md"
README = REPO / "README.md"

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)

SPECS = sorted(SPEC_DIR.glob("*.json"))


def test_there_are_example_specs():
    assert SPECS, f"no example specs in {SPEC_DIR}"


@pytest.mark.parametrize("path", SPECS, ids=lambda p: p.name)
def test_every_example_spec_parses_and_validates(path):
    spec = ProblemSpec.from_dict(json.loads(path.read_text(encoding="utf-8")))
    spec.validate()
    assert spec.estimand.describe()
    assert spec.model.describe()


@pytest.mark.parametrize("path", SPECS, ids=lambda p: p.name)
def test_every_example_spec_derives_and_survives_numerics(path, tmp_path):
    """Both assertions name the verdict that must follow, not one that must not.

    A bare `verdict != DERIVATION_FAILED` would hold for every other verdict too,
    including `NUMERICAL_VERIFICATION_FAILED`. With `skip_formal=True` and a numerical PASS there are
    exactly two admissible outcomes, and the second one carries an obligation:
    `CANDIDATE_NOT_EFFICIENT_FOR_MODEL` means a projection replaced the derived
    influence function, so the projection must be recorded.

    `UNSUPPORTED` is accepted only for a kind outside the declared coverage set
    (CONTINUOUS_SUPPORTED_KINDS).
    """
    from autoeif.numeric_continuous import CONTINUOUS_SUPPORTED_KINDS

    spec = ProblemSpec.from_dict(json.loads(path.read_text(encoding="utf-8")))
    spec.validate()
    r = run(spec, artifact_dir=tmp_path, skip_formal=True)
    if r.numerical.status == "UNSUPPORTED":
        # The discrete layer may decline for a STRUCTURAL reason it must
        # state (a functional whose derivative carries a marginal density is
        # not pathwise differentiable on a finitely supported law). That is
        # only acceptable when the continuous layer, which then stands alone,
        # actually passed -- "nothing tested" is never an example.
        assert r.numerical.reason, "UNSUPPORTED with no stated reason"
        assert r.numerical_continuous is not None
        assert r.numerical_continuous.status == "PASS", \
            r.numerical_continuous.to_dict()
    else:
        assert r.numerical.status == "PASS", r.numerical.failures
    if r.verdict == Verdict.CANDIDATE_NOT_EFFICIENT_FOR_MODEL:
        # The verdict must be backed by the tangent check that produced it, and
        # by a record of what happened to the candidate. Both sub-cases are
        # legitimate; what is not legitimate is the verdict with neither.
        assert r.tangent is not None and r.tangent.membership == "NOT_IN_TANGENT"
        assert r.projection is not None, (
            "a projection verdict with nothing recorded about the projection"
        )
        if r.projection.ok:
            assert r.projected_from_ir, (
                "the candidate was replaced by its projection with no record of "
                "what was derived"
            )
        else:
            assert r.projection.reason, (
                "no closed-form projection, and no reason given for that either"
            )
        assert any("not the" in w and "fficient one" in w for w in r.warnings), (
            "the report does not tell the reader the candidate is not efficient"
        )
    else:
        assert r.verdict == Verdict.NUMERICALLY_VERIFIED_ONLY, (
            f"{r.verdict}: {r.error}"
        )

    nc = r.numerical_continuous
    if nc is not None:
        kind = spec.estimand.kind
        no_evaluator = "no continuous Ψ evaluator for estimand kind" in nc.reason
        if kind in CONTINUOUS_SUPPORTED_KINDS:
            assert not no_evaluator, (
                f"{kind} is in CONTINUOUS_SUPPORTED_KINDS but the verifier says "
                f"it has no evaluator: {nc.reason}"
            )
            # It may still decline for a MODEL reason (no score directions),
            # but then it has to say so.
            assert nc.status == "PASS" or nc.reason, nc.to_dict()
        else:
            assert nc.status == "UNSUPPORTED" and no_evaluator, nc.to_dict()


# ---------------------------------------------------------------------------
# The gallery must describe reality
# ---------------------------------------------------------------------------
def _gallery_sections() -> dict:
    """Map spec filename → the fenced verdict block recorded for it."""
    text = GALLERY.read_text(encoding="utf-8")
    out = {}
    for match in re.finditer(r"^## `([^`]+)`$", text, flags=re.M):
        name = match.group(1)
        rest = text[match.end():]
        nxt = re.search(r"^## `", rest, flags=re.M)
        body = rest[: nxt.start()] if nxt else rest
        verdict = re.search(r"^verdict\s+(\S+)$", body, flags=re.M)
        sha = re.search(r"^candidate sha256\s+(\S+)$", body, flags=re.M)
        out[name] = {
            "verdict": verdict.group(1) if verdict else None,
            "sha": sha.group(1) if sha else None,
        }
    return out


def test_gallery_covers_every_example_spec():
    listed = set(_gallery_sections())
    on_disk = {p.name for p in SPECS}
    assert listed == on_disk, (
        f"docs/example-outputs.md is out of date. Regenerate it:\n"
        f"    PYTHONPATH=src python scripts/example_gallery.py\n"
        f"missing: {sorted(on_disk - listed)}  extra: {sorted(listed - on_disk)}"
    )


@pytest.mark.parametrize("path", SPECS, ids=lambda p: p.name)
def test_gallery_candidate_hash_still_matches(path, tmp_path):
    """The provenance hash is the binding between report, verifier and proof.

    If a derivation changes, this catches it before the gallery starts quoting a
    hash no run would reproduce.
    """
    recorded = _gallery_sections()[path.name]
    spec = ProblemSpec.from_dict(json.loads(path.read_text(encoding="utf-8")))
    spec.validate()
    r = run(spec, artifact_dir=tmp_path, skip_formal=True)
    assert recorded["sha"] == r.candidate_sha, (
        f"{path.name}: gallery records candidate sha {recorded['sha']}, "
        f"pipeline produces {r.candidate_sha}. Regenerate the gallery."
    )


@lean_available
@pytest.mark.slow
@pytest.mark.parametrize("path", SPECS, ids=lambda p: p.name)
def test_gallery_verdict_still_matches(path, tmp_path):
    recorded = _gallery_sections()[path.name]["verdict"]
    spec = ProblemSpec.from_dict(json.loads(path.read_text(encoding="utf-8")))
    spec.validate()
    r = run(spec, artifact_dir=tmp_path)
    assert recorded == r.verdict, (
        f"{path.name}: gallery says {recorded}, pipeline says {r.verdict}. "
        f"Regenerate with scripts/example_gallery.py."
    )


def test_gallery_never_calls_a_numerical_pass_a_proof():
    """`NUMERICALLY_VERIFIED_ONLY` must be accompanied by the disclaimer.

    Scanned per SECTION: a fixed character window can run past the disclaimer
    of a long influence function.
    """
    text = GALLERY.read_text(encoding="utf-8")
    sections = re.split(r"^## `", text, flags=re.M)
    for section in sections:
        if "NUMERICALLY_VERIFIED_ONLY" not in section:
            continue
        assert "not a proof" in section.lower(), (
            f"a NUMERICALLY_VERIFIED_ONLY example is presented without stating "
            f"that it is not a proof: {section.splitlines()[0]!r}"
        )


# ---------------------------------------------------------------------------
# Documentation links
# ---------------------------------------------------------------------------
_LINK = re.compile(r"\[[^\]]+\]\(([^)#]+)(?:#[^)]*)?\)")


def _local_links(path: Path):
    for target in _LINK.findall(path.read_text(encoding="utf-8")):
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        yield target


@pytest.mark.parametrize(
    "doc",
    [README] + sorted((REPO / "docs").glob("*.md")),
    ids=lambda p: p.name,
)
def test_local_documentation_links_resolve(doc):
    missing = [t for t in _local_links(doc) if not (doc.parent / t).exists()]
    assert not missing, f"{doc.name} links to non-existent paths: {missing}"


def _index_toctree_pages(index: Path):
    """Page names listed in the ``{toctree}`` blocks of the docs index."""
    names, inside = set(), False
    for line in index.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("```{toctree}"):
            inside = True
            continue
        if inside and stripped.startswith("```"):
            inside = False
            continue
        if inside and stripped and not stripped.startswith(":"):
            if "://" in stripped:
                continue
            target = stripped.rsplit("<", 1)[-1].rstrip(">").strip()
            names.add(Path(target).name + ".md")
    return names


def test_readme_points_at_every_doc_page():
    """A docs page nobody can reach from the README may as well not exist.

    The README links the documentation index rather than listing every page, so
    a page counts as reachable when the README links it directly or the index
    (which the README links) lists it in a toctree.
    """
    linked = {Path(t).name for t in _local_links(README)}
    assert "index.md" in linked, "README.md must link docs/index.md"
    linked |= _index_toctree_pages(REPO / "docs" / "index.md")
    pages = {p.name for p in (REPO / "docs").glob("*.md")}
    # Pages listed here are reached from other pages.
    exempt = {"changelog.md", "index.md", "faq.md", "quickstart.md", "theory.md",
              "choosing_an_estimand.md"}
    unreachable = pages - linked - exempt
    assert not unreachable, (
        f"docs pages reachable neither from README.md nor from the "
        f"docs/index.md toctree: {sorted(unreachable)}"
    )
