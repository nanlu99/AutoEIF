"""A merged measurement must be a measurement of the commit it is stamped with.

The three publishing scripts fan their work out in parallel, one shard per case,
and merge the shards back into an artifact stamped with the *current* ``HEAD``.
Shards carry a commit identity (``scripts/_provenance.py``); without it the
stamp would be an assertion nobody checks: a shard measured at commit X could
be published as a measurement of commit Y.

A stale shard reaches a merge easily: one job dies, its shard is never
rewritten, the previous run's file is still in the shard directory, and
``--merge`` finds a complete set and folds the stale row in. Without a commit
identity nothing in either file records that this happened.

These tests assert the *substance* of the refusal, not a form of words: the
offending label, the identity it was actually measured at, and the literal
command that re-measures it.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import _provenance as prov  # noqa: E402


def _head() -> str:
    """The commit `source_identity()` is expected to report right now.

    Mirrors its exact fallback: git's own answer when `.git` exists (the
    ordinary case), otherwise whatever `AUTOEIF_SOURCE_COMMIT` supplies (the
    isolated `git archive` extraction this suite also passes under). This is
    not a weakening of the assertions below: it is the same rule the production
    code follows, applied here so the test's expectation and the code's
    behaviour are computed the same way instead of by coincidence.
    """
    out = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                         capture_output=True, text=True, check=False)
    observed = out.stdout.strip()
    if observed:
        return observed
    return os.environ.get(prov.AUTOEIF_SOURCE_COMMIT_ENV) or "unknown"


@pytest.fixture(autouse=True)
def _frozen_tree_digest(monkeypatch):
    """Hold the working-tree digest still for the duration of a test.

    The digest is *meant* to move when the tree moves — that is the whole point
    of it — but a test that writes a shard and then merges it would otherwise
    be measuring whether anything else touched the checkout in between (an
    editor save, a concurrent build). Freezing it keeps these
    tests about the rule rather than about the stillness of the filesystem.
    The rule's sensitivity to a genuinely different digest is asserted
    separately, with a fabricated one.
    """
    monkeypatch.setattr(prov, "_tree_digest", lambda repo=None: "frozen0000000000")


# ---------------------------------------------------------------------------
# What a shard records
# ---------------------------------------------------------------------------
def test_identity_records_commit_dirtiness_and_tree_digest():
    ident = prov.source_identity()
    assert ident["commit"] == _head() and ident["commit"] != "unknown"
    assert isinstance(ident["dirty"], bool)
    # Present whether or not the tree is dirty, so the comparison is one rule
    # rather than two branches that can disagree.
    assert ident["tree_digest"] and ident["tree_digest"] != "unknown"


def test_the_tree_digest_is_really_computed_from_the_tree(monkeypatch):
    """Unfrozen: a real digest, and one that moves when a tracked file moves."""
    monkeypatch.undo()   # drop the autouse freeze
    before = prov._tree_digest(REPO)
    assert len(before) == 16 and all(c in "0123456789abcdef" for c in before)

    # A recorded modification to a tracked file must change the digest; that is
    # what lets two shards measured at one commit from different edits disagree.
    monkeypatch.setattr(prov, "_git", lambda repo, *a: (
        " M src/autoeif/ir.py" if a[:1] == ("status",) else "+++ patched"))
    assert prov._tree_digest(REPO) != before


def _git_with_head(head: str):
    """A fake `_git` reporting `head` for rev-parse and a clean status/diff.

    Built rather than using the real repo so this test's expectations do not
    depend on whether it happens to be run from a checkout or a `.git`-less
    `git archive` extraction — it must pass identically in both.
    """
    def _git(repo, *args):
        if args[:2] == ("rev-parse", "HEAD"):
            return head
        if args[:3] == ("rev-parse", "--short", "HEAD"):
            return head[:7]
        return ""  # status --porcelain / diff HEAD -- : clean
    return _git


def test_identity_records_whether_the_commit_was_observed_or_supplied(
    monkeypatch,
):
    """The supplied/observed distinction must be recorded, not just resolved.

    When `.git` answers for itself, `commit_source` is `"observed"` and a
    supplied commit is irrelevant noise. Take `.git` away (as a `git archive`
    extraction does) and a supplied commit is used, but the record must say
    so — a reader must never be able to mistake a supplied value for one git
    vouched for.
    """
    # Hermetic against the ambient environment: this suite is required to also
    # run with AUTOEIF_SOURCE_COMMIT set (the git-archive verification path),
    # and that value must not leak into a test that fakes its own `.git`.
    monkeypatch.delenv(prov.AUTOEIF_SOURCE_COMMIT_ENV, raising=False)

    fake_head = "1234567890" * 4
    monkeypatch.setattr(prov, "_git", _git_with_head(fake_head))
    observed = prov.source_identity()
    assert observed["commit"] == fake_head
    assert observed["commit_source"] == "observed"

    monkeypatch.setattr(prov, "_git", lambda repo, *a: "")  # no .git at all
    no_git = prov.source_identity(supplied_commit=None)
    assert no_git["commit"] == "unknown"
    assert no_git["commit_source"] == "unknown"

    supplied = prov.source_identity(supplied_commit="deadbeef" * 5)
    assert supplied["commit"] == "deadbeef" * 5
    assert supplied["commit_source"] == "supplied"

    monkeypatch.setenv(prov.AUTOEIF_SOURCE_COMMIT_ENV, "cafef00d" * 5)
    via_env = prov.source_identity()
    assert via_env["commit"] == "cafef00d" * 5
    assert via_env["commit_source"] == "supplied"


def test_a_supplied_commit_that_disagrees_with_git_is_refused(monkeypatch):
    """`.git`, when present, is never overridden — agreement or refusal only.

    A supplied commit is for the case where there is nothing to observe. When
    `.git` *is* present and it disagrees with what was supplied, that is a
    contradiction, not extra information, so it must raise rather than pick a
    winner silently (observed OR supplied, either one, would be laundering).
    Built on a fake `_git` (see `_git_with_head`) so this holds regardless of
    whether the suite happens to be running from a checkout or an extraction.
    """
    # See the hermeticity note in the previous test: strip any ambient
    # AUTOEIF_SOURCE_COMMIT before injecting a fake observed commit of our own.
    monkeypatch.delenv(prov.AUTOEIF_SOURCE_COMMIT_ENV, raising=False)

    fake_head = "abcdef0123" * 4
    monkeypatch.setattr(prov, "_git", _git_with_head(fake_head))

    with pytest.raises(prov.SuppliedCommitMismatch):
        prov.source_identity(supplied_commit="0" * 40)

    # Agreement is harmless, not an error.
    agreeing = prov.source_identity(supplied_commit=fake_head)
    assert agreeing["commit"] == fake_head
    assert agreeing["commit_source"] == "observed"


def test_stamp_attaches_the_identity_to_a_shard_payload():
    row = {"label": "mean", "verdict": "FORMALLY_VERIFIED"}
    prov.stamp(row)
    assert prov.PROVENANCE_KEY in row
    assert row[prov.PROVENANCE_KEY]["commit"] == _head()
    # The measured fields are untouched.
    assert row["label"] == "mean" and row["verdict"] == "FORMALLY_VERIFIED"


# ---------------------------------------------------------------------------
# The rule itself
# ---------------------------------------------------------------------------
def _write(tmp_path: Path, name: str, ident) -> Path:
    payload = {"label": name, "measured": True}
    if ident is not None:
        payload[prov.PROVENANCE_KEY] = ident
    p = tmp_path / f"{name}.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    return p


def test_a_uniform_current_set_merges():
    """The check must not simply refuse everything."""
    ident = prov.source_identity()
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        shards = [(n, _write(Path(d), n, ident)) for n in ("a", "b", "c")]
        assert prov.identity_problems(shards) == []


def test_a_shard_from_another_commit_is_refused_by_name():
    ident = prov.source_identity()
    stale = dict(ident, commit="0" * 40, commit_short="0000000")
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        shards = [("fresh", _write(Path(d), "fresh", ident)),
                  ("stale", _write(Path(d), "stale", stale))]
        problems = prov.identity_problems(
            shards, rerun="python scripts/results_snapshot.py --only {label}")
    text = "\n".join(problems)
    assert problems, "a shard from another commit must not merge"
    assert "stale" in text, "the refusal must name the offending shard"
    assert "0000000" in text, "…and the identity it was actually measured at"
    assert "--only stale" in text, "…and the command that re-measures it"
    # The shard that IS current must not be blamed.
    assert "- fresh:" not in text


def test_a_shard_with_no_identity_is_refused():
    """An unidentified shard IS the stale case, not an exemption from it.

    Shards written without an identity stamp (for example by an older checkout)
    have no identity. Treating that as "probably fine" would let exactly the
    files most likely to be stale through.
    """
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        shards = [("ancient", _write(Path(d), "ancient", None))]
        problems = prov.identity_problems(shards, rerun="re-run {label}")
    text = "\n".join(problems)
    assert problems and "ancient" in text and "no recorded commit" in text


def test_same_commit_different_working_tree_is_refused():
    """A commit does not identify a dirty tree, so the digest is part of the key.

    Two shards measured at the same commit but from different uncommitted edits
    are measurements of two different programs. Comparing commits alone would
    call them equal.
    """
    ident = prov.source_identity()
    other_tree = dict(ident, dirty=True, tree_digest="ffffffffffffffff")
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        shards = [("edited", _write(Path(d), "edited", other_tree))]
        problems = prov.identity_problems(shards)
    text = "\n".join(problems)
    assert problems, "a different working tree at the same commit must refuse"
    assert "ffffffffffffffff" in text and "dirty tree" in text


def test_markdown_shards_carry_their_identity_in_a_sidecar():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        shard = Path(d) / "mean.md"
        shard.write_text("## mean\n", encoding="utf-8")
        assert prov.read_identity(shard) is None       # before
        prov.write_sidecar(shard)
        assert prov.read_identity(shard)["commit"] == _head()   # after
        assert prov.identity_problems([("mean", shard)]) == []
        # The sidecar must not leak into the rendered page.
        assert shard.read_text(encoding="utf-8") == "## mean\n"


def test_merged_provenance_records_the_identity_it_verified():
    ident = prov.source_identity()
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        shards = [(n, _write(Path(d), n, ident)) for n in ("a", "b")]
        block = prov.merged_provenance(shards)
    assert block["source"]["commit"] == _head()
    assert block["merged_from_shards"] is True
    assert {s["label"] for s in block["shards"]} == {"a", "b"}


# ---------------------------------------------------------------------------
# The three publishing scripts, end to end through their real `--merge`
# ---------------------------------------------------------------------------
def test_results_snapshot_merge_refuses_a_stale_shard(tmp_path, capsys):
    import results_snapshot as rs

    ident = prov.source_identity()
    stale_label = rs.CASES[0][0]
    stale = dict(ident, commit="1" * 40, commit_short="1111111")
    for label, _family, _spec in rs.CASES:
        row = {"label": label, "verdict": "FORMALLY_VERIFIED", "mutations": {},
               "proof_scope": {}, "family": "x",
               prov.PROVENANCE_KEY: stale if label == stale_label else ident}
        (tmp_path / f"{label}.json").write_text(json.dumps(row),
                                                encoding="utf-8")

    rc = rs.main(["--merge", "--shard-dir", str(tmp_path),
                  "-o", str(tmp_path / "snapshot.json")])
    out = capsys.readouterr().out
    assert rc == 1, "a stale shard must stop the merge"
    assert not (tmp_path / "snapshot.json").exists(), \
        "nothing may be written when provenance disagrees"
    assert stale_label in out and "1111111" in out
    assert f"--only {stale_label}" in out


def test_capability_table_merge_refuses_a_stale_shard(tmp_path, capsys,
                                                      monkeypatch):
    import capability_table as ct

    monkeypatch.setattr(ct, "SHARDS", tmp_path)
    ident = prov.source_identity()
    labels = ct._labels()
    stale = dict(ident, commit="2" * 40, commit_short="2222222")
    for i, label in enumerate(labels):
        row = {"name": ct.CASES[i]["name"], "declared_eif": False,
               "family": "x", "formal": "OK",
               prov.PROVENANCE_KEY: stale if i == 0 else ident}
        (tmp_path / f"{label}.json").write_text(json.dumps(row),
                                                encoding="utf-8")

    rc = ct.main(["--merge"])
    err = capsys.readouterr().err
    assert rc == 1
    assert labels[0] in err and "2222222" in err
    assert f"--only {labels[0]}" in err


def test_example_gallery_merge_refuses_a_stale_shard(tmp_path, capsys,
                                                     monkeypatch):
    import example_gallery as eg

    monkeypatch.setattr(eg, "SHARDS", tmp_path)
    specs = sorted(eg.SPEC_DIR.glob("*.json"))
    assert specs, "the gallery has no specs to shard"
    ident = prov.source_identity()
    stale = dict(ident, commit="3" * 40, commit_short="3333333")
    for i, p in enumerate(specs):
        shard = tmp_path / f"{p.stem}.md"
        shard.write_text(f"## {p.stem}\n", encoding="utf-8")
        prov.sidecar_path(shard).write_text(
            json.dumps(stale if i == 0 else ident), encoding="utf-8")

    out_page = tmp_path / "example-outputs.md"
    rc = eg.main(["--merge", "-o", str(out_page)])
    err = capsys.readouterr().err
    assert rc == 1
    assert not out_page.exists(), "the page must not be written"
    assert specs[0].stem in err and "3333333" in err
    assert f"--only {specs[0].stem}" in err


def test_two_unmeasured_identities_do_not_match_each_other(monkeypatch):
    """`unknown` == `unknown` is not agreement. If git cannot identify the tree,
    the current identity and every shard stamped the same way would otherwise
    compare equal and merge as one measurement."""
    import tempfile

    unknown = {"commit": "unknown", "tree_digest": "unknown", "dirty": False}
    monkeypatch.setattr(prov, "merge_reference_identity", lambda repo=None: dict(unknown))
    with tempfile.TemporaryDirectory() as d:
        shards = [("a", _write(Path(d), "a", dict(unknown))),
                  ("b", _write(Path(d), "b", dict(unknown)))]
        problems = prov.identity_problems(shards)
    text = "\n".join(problems)
    assert problems
    assert "could not be measured" in text
    assert "a:" in text and "b:" in text


def test_a_shard_with_an_unmeasured_digest_is_refused_against_a_real_tree():
    import tempfile

    ident = dict(prov.source_identity(), tree_digest="unknown")
    with tempfile.TemporaryDirectory() as d:
        problems = prov.identity_problems([("half", _write(Path(d), "half", ident))])
    assert problems and "half" in "\n".join(problems)
