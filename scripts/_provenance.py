"""Commit identity for sharded measurements.

Three publishing scripts fan their work out in parallel and merge the pieces
back: ``results_snapshot.py`` (``results/snapshot/results_snapshot.json``), ``capability_table.py``
(the measured table in ``docs/capability.md``) and ``example_gallery.py``
(``docs/example-outputs.md``).
Each ``--only`` job writes one shard; ``--merge`` combines them.

**The defect this module prevents.** A shard that recorded only *what* was
measured, and nothing about *when* or *against which source*, would be merged
into an artifact stamped with whatever ``HEAD`` happened to be at merge time. So
a shard measured at commit X could be published as a measurement of commit Y, with
nothing in either file to show it. The commonest route is mundane: one job of
eighteen fails, its shard is never rewritten, the previous run's file survives
in the shard directory, and ``--merge`` silently folds a stale row into a fresh
table. That is the same class of defect as an inflated evaluation count — a
number attributed to work that did not produce it — and it is not detectable
after the fact.

**The rule.** Every shard carries a :func:`source_identity`, and every merge
compares the identities of all shards against each other and against the current
tree. Disagreement is a refusal that names the offenders and the exact command
that re-measures each one.

**Why the identity is not just the commit.** A dirty working tree means the
commit does not determine the source that was measured. So the identity is the
pair ``(commit, tree_digest)``, where ``tree_digest`` hashes ``git status
--porcelain`` (which names untracked files) together with ``git diff HEAD``
(which carries the content of tracked modifications). Two shards measured from
the same dirty tree agree; two measured from different edits of the same commit
do not. The artifact records ``dirty`` as well, so a reader is never told that
a commit pins a source when it does not.

Known limit, stated rather than hidden: the digest covers an untracked file's
*path* but not its *contents*, because enumerating and hashing untracked content
is unbounded work. Editing an untracked, non-ignored ``.py`` file between two
shard jobs is therefore invisible to this check. Committing the file, or leaving
it ignored, both make it visible again.

**There is deliberately no override flag.** The honest way past a refusal is to
re-measure, or to commit the tree you measured. An escape hatch here would be
used exactly when the resulting number is least trustworthy.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "PROVENANCE_KEY",
    "AUTOEIF_SOURCE_COMMIT_ENV",
    "SuppliedCommitMismatch",
    "source_identity",
    "merge_reference_identity",
    "stamp",
    "read_identity",
    "sidecar_path",
    "write_sidecar",
    "identity_problems",
    "format_refusal",
    "describe",
]

#: The key a JSON shard carries its identity under. Leading underscore so it
#: sorts away from the measured fields and cannot collide with one.
PROVENANCE_KEY = "_shard_provenance"

REPO = Path(__file__).resolve().parents[1]


def _git(repo: Path, *args: str) -> str:
    """Run git in ``repo`` and return stripped stdout, or ``""`` on failure.

    A missing git, or a source tree that is not a checkout, must not crash a
    measurement; it must produce an identity that is visibly unknown so the
    merge refuses rather than proceeds.
    """
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True, text=True, check=False, timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if out.returncode != 0:
        return ""
    return out.stdout.strip()


def _digest_of(status: str, diff: str) -> str:
    """The digest rule, in one place, so the clean-tree constant cannot drift."""
    h = hashlib.sha256()
    h.update(status.encode("utf-8", "replace"))
    h.update(b"\x00")
    h.update(diff.encode("utf-8", "replace"))
    return h.hexdigest()[:16]


def _tree_digest(repo: Path) -> str:
    """A short hash distinguishing working trees that share a commit."""
    return _digest_of(_git(repo, "status", "--porcelain"),
                      _git(repo, "diff", "HEAD", "--"))


#: Env var pinning the tree identity a MERGE compares against.
#:
#: A merge step that writes more than one file cannot compare against "the tree
#: right now", because its own first write changes the answer (merging the
#: capability table rewrites docs/capability.md, after which a following
#: gallery merge would see a dirty tree and report good shards as "not measured
#: from the current source tree"). The caller therefore captures the identity
#: once, before any write, and exports it here so every merge compares against
#: the same pre-write state.
#:
#: It can only ever make the check compare against an EARLIER state, never skip
#: it: a stale shard is still caught, because its commit still disagrees.
PINNED_IDENTITY_ENV = "AUTOEIF_PROVENANCE_PIN"


#: Env var supplying the commit identity when the source tree has no ``.git``
#: at all — a `git archive` extraction, a release tarball, a container image
#: built from one. This is NOT the `AUTOEIF_PROVENANCE_PIN` mechanism above:
#: it never overrides an observed commit, it only fills in for one that does
#: not exist to observe. See `source_identity` for the exact rule.
AUTOEIF_SOURCE_COMMIT_ENV = "AUTOEIF_SOURCE_COMMIT"


class SuppliedCommitMismatch(ValueError):
    """Raised when `.git` is present and disagrees with a supplied commit.

    A tree that has `.git` has an observed commit; a caller (or the
    environment) supplying a different one is not "extra information", it is
    a contradiction, and the honest response is to refuse rather than pick a
    winner silently.
    """


def source_identity(
    repo: Path = REPO,
    *,
    supplied_commit: Optional[str] = None,
) -> Dict[str, Any]:
    """The identity of the source tree a measurement is being taken from.

    **Never influenced by the environment when `.git` is present.** A
    measurement is stamped with the tree it was actually taken from, full
    stop. `AUTOEIF_PROVENANCE_PIN` does not influence `stamp()` or
    `write_sidecar()`: otherwise an all-zero commit in the environment would
    produce shards *stamped* with an all-zero commit.

    Merge comparison alone may use a pinned reference; see
    :func:`merge_reference_identity`.

    **The one case that legitimately has no observed commit.** A `git
    archive` extraction (or anything built from one) has no `.git`, so there
    is nothing to observe — `git rev-parse HEAD` fails by construction, not
    by defect. For exactly that case, and no other, a commit may be supplied
    explicitly: via the ``supplied_commit`` parameter, or the
    ``AUTOEIF_SOURCE_COMMIT`` environment variable (parameter wins if both are
    given). The rule that keeps this from becoming another laundering path:

    * `.git` present → the observed commit always wins. A supplied commit
      that *agrees* is redundant and harmless; one that *disagrees* raises
      :class:`SuppliedCommitMismatch` rather than being silently resolved
      either way.
    * `.git` absent → the supplied commit (if any) is used, and the record
      says so via ``commit_source: "supplied"`` rather than ``"observed"``,
      so a reader can never mistake a supplied value for one git vouched for.
    * Neither → ``commit`` stays ``"unknown"`` and ``commit_source`` is
      ``"unknown"``.

    Tree digest and dirtiness are unaffected by any of this: they are
    computed from ``git status``/``git diff`` alone, so a
    `.git`-less tree is (correctly) reported as clean with the constant
    clean-tree digest — there is nothing to observe there either, and
    supplying a commit does not manufacture a tree state that was not
    observed.
    """
    observed = _git(repo, "rev-parse", "HEAD")
    supplied = (supplied_commit if supplied_commit is not None
               else os.environ.get(AUTOEIF_SOURCE_COMMIT_ENV) or None)

    if observed:
        if supplied and supplied != observed:
            raise SuppliedCommitMismatch(
                f"{AUTOEIF_SOURCE_COMMIT_ENV}={supplied!r} disagrees with the "
                f"commit observed from .git ({observed!r}) in {repo}. "
                f"A tree with .git reports its own observed commit; it is "
                f"not overridden by a supplied one, so this is refused "
                f"rather than silently resolved either way."
            )
        commit = observed
        commit_short = _git(repo, "rev-parse", "--short", "HEAD") or "unknown"
        commit_source = "observed"
    elif supplied:
        commit = supplied
        commit_short = supplied[:12]
        commit_source = "supplied"
    else:
        commit = "unknown"
        commit_short = "unknown"
        commit_source = "unknown"

    dirty = bool(_git(repo, "status", "--porcelain"))
    return {
        "commit": commit,
        "commit_short": commit_short,
        # Whether `commit` came from git itself or from the caller/environment
        # — kept separate from `commit` so a reader never has to guess which
        # one they are looking at.
        "commit_source": commit_source,
        "dirty": dirty,
        # Present even when clean, so the comparison is one uniform rule
        # rather than two branches that can disagree.
        "tree_digest": _tree_digest(repo),
        "measured_at": _dt.datetime.now(_dt.timezone.utc)
                          .replace(microsecond=0).isoformat(),
    }


#: `_tree_digest` of a clean tree: empty `status --porcelain`, empty `diff`.
#: Computed rather than hard-coded so it cannot drift from the function.
CLEAN_TREE_DIGEST = _digest_of("", "")


def _is_clean_identity(identity: Dict[str, Any]) -> bool:
    """Does this identity describe a clean tree, verifiably?

    The only claim a merge reference is allowed to make that the current state
    does not already support. Anything else — an arbitrary digest, a dirty tree
    the caller asserts was clean — is unverifiable and refused.
    """
    return (identity.get("dirty") is False
            and identity.get("tree_digest") == CLEAN_TREE_DIGEST)


def merge_reference_identity(repo: Path = REPO) -> Dict[str, Any]:
    """The identity a MERGE compares shards against.

    Normally the current tree. A merge that writes more than one file cannot use
    "the tree right now" for its second check, because its own first write
    changed it — a merge that rewrites `README.md` and then compared the
    gallery shards against that newly-dirty tree, refusing shards measured from
    exactly the right commit.

    So the merge captures this once, before any write, and passes it through
    `AUTOEIF_PROVENANCE_PIN`. This function is the ONLY reader of that variable:
    it can move the comparison target to an earlier state, and it can never
    change what a measurement is stamped with.

    A pin whose commit differs from HEAD is refused rather than honoured — the
    variable exists to freeze the *dirty/clean* state across one merge, not to
    relabel which commit was measured.
    """
    current = source_identity(repo)
    raw = os.environ.get(PINNED_IDENTITY_ENV)
    if not raw:
        return current
    try:
        pinned = json.loads(raw)
    except ValueError:
        return current
    if not isinstance(pinned, dict):
        return current
    if pinned.get("commit") != current.get("commit"):
        # Refusing a pin that claims a different commit is what stops the
        # variable being a way to launder a stale measurement.
        return current
    # …and it may not invent a TREE: a stale shard carrying
    # `tree_digest='unmeasured-tree'` must not pass when only the commit is
    # compared.
    #
    # The pin cannot simply be required to EQUAL the current digest — the whole
    # reason it exists is that the current digest has changed, because the first
    # merge in a multi-file merge already wrote a file. So it is constrained to
    # the one state that is independently verifiable: a CLEAN tree at this
    # commit. `_tree_digest` of a clean tree is a constant (empty status, empty
    # diff), so "the tree was clean when the merge started" is checkable after
    # the fact, whereas "the tree looked like X" is not.
    #
    # A merge that begins on a dirty tree therefore gets no pin and compares
    # against the real thing, which is the conservative behaviour anyway.
    if not _is_clean_identity(pinned):
        return current
    return pinned


def stamp(payload: Dict[str, Any], repo: Path = REPO) -> Dict[str, Any]:
    """Attach the current source identity to a shard payload, in place."""
    payload[PROVENANCE_KEY] = source_identity(repo)
    return payload


def sidecar_path(shard: Path) -> Path:
    """Where a non-JSON shard (the Markdown gallery) keeps its identity."""
    return shard.with_name(shard.name + ".provenance.json")


def write_sidecar(shard: Path, repo: Path = REPO) -> Path:
    """Record the identity beside a shard whose own format has no room for it."""
    path = sidecar_path(shard)
    path.write_text(json.dumps(source_identity(repo), indent=2),
                    encoding="utf-8")
    return path


def read_identity(shard: Path) -> Optional[Dict[str, Any]]:
    """The identity recorded for ``shard``, or ``None`` if it carries none.

    ``None`` is the signal for "written by a revision that predates this
    check", and is treated as a refusal by :func:`identity_problems` — an
    unidentified shard is exactly the stale-shard case, not an exemption
    from it.
    """
    if shard.suffix == ".json":
        try:
            payload = json.loads(shard.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if isinstance(payload, dict):
            ident = payload.get(PROVENANCE_KEY)
            if isinstance(ident, dict):
                return ident
        return None
    side = sidecar_path(shard)
    if not side.is_file():
        return None
    try:
        ident = json.loads(side.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return ident if isinstance(ident, dict) else None


def _key(ident: Dict[str, Any]) -> Tuple[str, str]:
    return (str(ident.get("commit", "unknown")),
            str(ident.get("tree_digest", "unknown")))


def _unknown(ident: Dict[str, Any]) -> bool:
    """True when either half of the comparison key was never measured."""
    return any(part in ("", "unknown", "None") for part in _key(ident))


def describe(ident: Optional[Dict[str, Any]]) -> str:
    """One-line human rendering of an identity, for refusal messages."""
    if ident is None:
        return "no recorded commit"
    short = ident.get("commit_short") or str(ident.get("commit", "unknown"))[:12]
    state = "dirty tree" if ident.get("dirty") else "clean tree"
    digest = ident.get("tree_digest", "unknown")
    return f"{short} ({state}, tree {digest})"


def identity_problems(
    shards: Sequence[Tuple[str, Path]],
    *,
    repo: Path = REPO,
    rerun: str = "",
) -> List[str]:
    """Problems that must stop a merge, one line each. Empty means merge.

    ``shards`` is ``[(label, path), …]``. ``rerun`` is a format string with a
    ``{label}`` placeholder giving the command that re-measures one shard; it
    is appended to each offending line so the reader does not have to work it
    out from the script's ``--help``.

    Both comparisons matter and neither implies the other:

    * shard vs **current tree** — the merged artifact is stamped with the
      current commit, so a shard from another tree would be published under a
      commit that did not produce it;
    * shard vs **shard** — a merge of measurements from two different trees is
      not a measurement of either, even if one of them happens to be current.
    """
    current = merge_reference_identity(repo)
    problems: List[str] = []
    offenders: List[Tuple[str, Optional[Dict[str, Any]]]] = []

    # An identity that could not be measured matches nothing, including
    # another unmeasured one: two "unknown" keys comparing equal would let
    # shards from unidentifiable trees merge as if they were one measurement.
    if _unknown(current):
        problems.append(
            "the current source tree's identity could not be measured "
            f"({describe(current)}); a merge cannot attribute its result to it."
        )
    for label, path in shards:
        ident = read_identity(path)
        if (ident is None or _unknown(ident) or _unknown(current)
                or _key(ident) != _key(current)):
            offenders.append((label, ident))

    if offenders:
        problems.append(
            f"{len(offenders)} shard(s) were not measured from the current "
            f"source tree {describe(current)}. A merged result is stamped with "
            f"the CURRENT commit, so publishing these would attribute a stale "
            f"measurement to it."
        )
        for label, ident in offenders:
            line = f"  - {label}: {describe(ident)}"
            if rerun:
                line += f"\n      re-measure: {rerun.format(label=label)}"
            problems.append(line)
    return problems


def format_refusal(problems: Iterable[str]) -> str:
    return "\n".join(problems)


def merged_provenance(
    shards: Sequence[Tuple[str, Path]],
    *,
    repo: Path = REPO,
) -> Dict[str, Any]:
    """The provenance block a merged artifact should carry.

    Called only after :func:`identity_problems` returned empty, so every shard
    shares one identity; the block records that identity, the per-shard
    timestamps, and the fact that the numbers came from shards at all.
    """
    current = merge_reference_identity(repo)
    return {
        "source": {k: current[k] for k in
                   ("commit", "commit_short", "dirty", "tree_digest")},
        "merged_from_shards": True,
        "shards": [
            {"label": label, **(read_identity(path) or {})}
            for label, path in shards
        ],
    }
