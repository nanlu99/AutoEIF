#!/usr/bin/env python3
"""Print the git tree id of a directory of the working tree.

The id is the one ``git rev-parse HEAD:<dir>`` gives once the directory is committed as it is now, so a
recorded run can be matched to a commit whether or not the working tree was clean when it ran. The files
are those git would track (``git ls-files --cached --others --exclude-standard``, minus deleted ones);
they are hashed as git blobs and the trees are built in memory. Nothing is written to the repository.

Usage: tree_id.py REPO DIR   (DIR relative to REPO, e.g. ``src``)
"""
from __future__ import annotations

import hashlib
import os
import stat
import subprocess
import sys
from pathlib import Path


def _object_id(kind: str, payload: bytes) -> bytes:
    return hashlib.sha1(kind.encode() + b" " + str(len(payload)).encode() + b"\0" + payload).digest()


def _entry(path: Path) -> tuple[bytes, bytes]:
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode):
        return b"120000", _object_id("blob", os.fsencode(os.readlink(path)))
    mode = b"100755" if info.st_mode & stat.S_IXUSR else b"100644"
    return mode, _object_id("blob", path.read_bytes())


def _tree(node: dict) -> bytes:
    entries = []
    for name, value in node.items():
        if isinstance(value, dict):
            entries.append((name + b"/", b"40000 " + name, _tree(value)))
        else:
            mode, oid = value
            entries.append((name, mode + b" " + name, oid))
    entries.sort(key=lambda item: item[0])
    return _object_id("tree", b"".join(head + b"\0" + oid for _, head, oid in entries))


def tree_id(repo: Path, directory: str) -> str:
    listed = subprocess.run(
        ["git", "-C", str(repo), "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", directory],
        check=True, capture_output=True).stdout
    prefix = Path(directory).parts
    root: dict = {}
    for raw in sorted(set(filter(None, listed.split(b"\0")))):
        relative = Path(os.fsdecode(raw))
        path = repo / relative
        if not path.is_symlink() and not path.is_file():
            continue  # tracked but deleted in the working tree
        parts = relative.parts[len(prefix):]
        node = root
        for part in parts[:-1]:
            node = node.setdefault(os.fsencode(part), {})
        node[os.fsencode(parts[-1])] = _entry(path)
    return _tree(root).hex()


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    print(tree_id(Path(sys.argv[1]), sys.argv[2].rstrip("/")))
