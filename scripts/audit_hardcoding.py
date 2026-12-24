"""Deterministic source triage; no imports of AutoEIF and no model calls.

Run: python scripts/audit_hardcoding.py [--root REPO] [--check-case-ids]
JSON on stdout is stable (sorted paths/locations, no timestamps). A hit is a
review candidate, not proof of semantic dispatch. Case-ID exceptions are exact
literal hashes, not file exemptions. Comments are not Python literals;
docstrings are inventoried and individually pinned too.
Dynamic string construction/aliases and non-Python assets need separate review.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
from pathlib import Path

CASE_ID = re.compile(r"(?<![A-Za-z0-9])[A-Z][0-9]{2}[a-z]?(?![A-Za-z0-9])")
SYMBOL = re.compile(r"(?:Y|A|X|Z|R|D)(?:_star)?\Z")
BENCHMARK = re.compile(r"benchmark|literature_eif|case_id|gold", re.I)

# Each entry pins the full decoded literal, enclosing scope, containing AST
# statement and count; moving it into a comparison invalidates it.
# The scanner never updates these entries.
REVIEWED_CASE_LITERALS: dict[tuple[str, str, str], tuple[str, int]] = {
    ('src/autoeif/formal/nmdp2_value_codegen.py', 'literal|_Atoms.F01|c22b50d9f8f9b1a105e9c3114514fe9b7152d27e10682812291c554041b11e99', 'f47c886e1e7e1f6cd0fa0c1db2ed5ca56c6174f219b9eb3d83339ebe86c2f76b'): ('joint-density-atom-not-case', 1),
    ('src/autoeif/nl.py', 'literal||d2cf6cb1a826f6a914db6bc68a9ff0ae3973ecaf3ed45ab0b3f5d3f7380962cc', '23430fdd92a8f39cb78628929c482aefd42536d0df9c031e0c507b8f0f3650d7'): ('coordinate-example', 1),
    ('src/autoeif/nl.py', 'literal||d2cf6cb1a826f6a914db6bc68a9ff0ae3973ecaf3ed45ab0b3f5d3f7380962cc', '31a8436e02171099d012f5643481b5b79c08b00cafcb3fc02bc9667533392524'): ('coordinate-example', 1),
    ('src/autoeif/nl.py', 'literal||d2cf6cb1a826f6a914db6bc68a9ff0ae3973ecaf3ed45ab0b3f5d3f7380962cc', '92d0bb78b425e1275480214bf6de0797f77858a02eafcb90763a199bf449c9aa'): ('coordinate-example', 1),
    ('src/autoeif/nl.py', 'literal||d2cf6cb1a826f6a914db6bc68a9ff0ae3973ecaf3ed45ab0b3f5d3f7380962cc', '9d3bc3f38e03508a490f81cfd5a6079e1cb1e7a6393e81f08ffc4343e845f2fb'): ('coordinate-example', 1),
}


def literal_key(path: str, context: str, value: str) -> tuple[str, str, str]:
    return path, context, hashlib.sha256(value.encode()).hexdigest()


def scan_source(source: str, path: str) -> list[dict]:
    """Inspect literals, comparisons, subscripts and shape/count conditions."""
    tree = ast.parse(source, filename=path)  # Syntax errors fail closed.
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    docs = {
        node.body[0].value
        for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and node.body and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
        and isinstance(node.body[0].value.value, str)
    }
    findings = []
    statement_hashes: dict[ast.AST, str] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Constant):
            continue
        ancestors = []
        parent = parents.get(node)
        while parent is not None:
            ancestors.append(parent)
            parent = parents.get(parent)
        # A string nested anywhere in a comparison is not documentation.
        comparison = any(isinstance(p, ast.Compare) for p in ancestors)
        context = ('docstring' if node in docs else
                   'comparison' if comparison else
                   'subscript' if isinstance(parents.get(node), ast.Subscript) else
                   'literal')
        scopes = [p.name for p in reversed(ancestors)
                  if isinstance(p, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))]
        statement = next(p for p in ancestors if isinstance(p, ast.stmt))
        if statement not in statement_hashes:
            shape = ast.dump(statement, include_attributes=False)
            statement_hashes[statement] = hashlib.sha256(shape.encode()).hexdigest()
        usage = '|'.join((context, '.'.join(scopes), statement_hashes[statement]))
        value = node.value
        kinds = []
        if isinstance(value, str):
            if CASE_ID.search(value):
                kinds.append('case-id')
            if BENCHMARK.search(value):
                kinds.append('benchmark-text')
            if SYMBOL.fullmatch(value) and node not in docs:
                kinds.append('symbol-comparison' if comparison else 'symbol-name')
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            if abs(value) >= 2 or (isinstance(value, float) and value not in (0, 1, 2)):
                kinds.append('numeric-constant')
            comparisons = [a for a in ancestors if isinstance(a, ast.Compare)]
            dimension_names = {'shape', 'rank', 'ndim', 'dimension', 'horizon', 'stages'}
            if any(
                (isinstance(p, ast.Call) and isinstance(p.func, ast.Name) and p.func.id == 'len')
                or (isinstance(p, ast.Name) and p.id in dimension_names)
                or (isinstance(p, ast.Attribute) and p.attr in dimension_names)
                or (isinstance(p, ast.Constant) and isinstance(p.value, str)
                    and p.value in dimension_names)
                for a in comparisons for p in ast.walk(a)
            ):
                kinds.append('fixed-dimension')
        for kind in kinds:
            reason = (REVIEWED_CASE_LITERALS.get(literal_key(path, usage, value))
                      if kind == 'case-id' else None)
            reason = reason[0] if reason else None
            classification = ('legitimate' if reason or context == 'docstring' else
                              'suspicious')
            findings.append({
                'path': path, 'line': node.lineno, 'column': node.col_offset,
                'kind': kind, 'context': context, 'usage': usage, 'value': value,
                'classification': classification, 'review': reason,
                'allowlisted': reason is not None,
            })
    return sorted(findings, key=lambda f: (f['path'], f['line'], f['column'], f['kind']))


def scan(root: Path) -> list[dict]:
    source_root = root / 'src'
    if not source_root.is_dir():
        raise ValueError(f'missing source directory: {source_root}')
    paths = sorted(source_root.rglob('*.py'))
    if not paths:
        raise ValueError('no Python source files found')
    return [hit for path in paths
            for hit in scan_source(path.read_text(encoding='utf-8'), path.relative_to(root).as_posix())]


def unreviewed_case_ids(findings: list[dict]) -> list[dict]:
    counts: dict[tuple[str, str, str], int] = {}
    unexpected = []
    for finding in findings:
        if finding['kind'] != 'case-id':
            continue
        key = literal_key(finding['path'], finding['usage'], finding['value'])
        counts[key] = counts.get(key, 0) + 1
        reviewed = REVIEWED_CASE_LITERALS.get(key)
        if reviewed is None or counts[key] > reviewed[1]:
            unexpected.append(finding)
    return unexpected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--check-case-ids', action='store_true')
    args = parser.parse_args()
    findings = scan(args.root)
    print(json.dumps({'schema': 'autoeif.hardcoding-audit.v1', 'findings': findings},
                     indent=2, sort_keys=True))
    return int(args.check_case_ids and bool(unreviewed_case_ids(findings)))


if __name__ == '__main__':
    raise SystemExit(main())
