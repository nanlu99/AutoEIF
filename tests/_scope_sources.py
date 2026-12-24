"""Test-only source inventory; these declarations are not proof acceptance."""
from __future__ import annotations

import ast
import inspect
import symtable
import textwrap
from dataclasses import replace

from autoeif.formal import request_declarations
from autoeif.formal.scope import ProofScope


def _scope_keywords(call):
    return any(keyword.arg in ProofScope.__dataclass_fields__ and keyword.arg != "notes"
               for keyword in call.keywords)


class _Sources(str):
    """Original source plus keyword nodes of independently resolved aliases."""

    def __new__(cls, source, aliases):
        result = super().__new__(cls, source)
        result.constructor_aliases = tuple(aliases)
        return result


def _lexically_bound(source):
    """Conservatively refuse aliases bound in ANY nested lexical scope."""
    pending = list(symtable.symtable(source, "<scope inventory>", "exec").get_children())
    names = set()
    while pending:
        table = pending.pop()
        names.update(symbol.get_name() for symbol in table.get_symbols()
                     if (symbol.is_local() or symbol.is_free() or symbol.is_nonlocal()
                         or symbol.is_assigned() or symbol.is_imported()))
        pending.extend(table.get_children())
    return names


def scope_sources(obj, delegates=(), *, declarations=request_declarations):
    """Follow actual qualified calls, without executing a constructor/generator.

    Only called declaration functions enter the inventory. Ambiguous lexical
    bindings are refused, rather than resolved from an unrelated module global.
    Qualified real ProofScope constructors are resolved by actual class identity.
    The returned string preserves source text; alias facts are separate metadata.
    """
    pending = [obj, *delegates]
    seen = set()
    parts = []
    aliases = []
    while pending:
        current = pending.pop(0)
        if id(current) in seen:
            continue
        seen.add(id(current))
        source = textwrap.dedent(inspect.getsource(current))
        # A column-zero multiline literal can keep a method indented after
        # dedent. A surrounding suite preserves its original Python tokens.
        try:
            tree = ast.parse(source)
        except IndentationError:
            source = "if True:\n" + source
            tree = ast.parse(source)
        parts.append(source)
        namespace = vars(inspect.getmodule(current))
        bound = _lexically_bound(source)
        for assignment in ast.walk(tree):
            if isinstance(assignment, (ast.Attribute, ast.Subscript)) and isinstance(
                    assignment.ctx, (ast.Store, ast.Del)):
                receiver = assignment.value
                while isinstance(receiver, (ast.Attribute, ast.Subscript)):
                    receiver = receiver.value
                if isinstance(receiver, ast.Name):
                    bound.add(receiver.id)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Name):
                name = node.func.id
                if namespace.get(name) is ProofScope or name == "ProofScope":
                    if name in bound or namespace.get(name) is not ProofScope:
                        raise ValueError("ambiguous scope constructor: " + name)
                    if name != "ProofScope":
                        aliases.append(node)
                elif _scope_keywords(node):
                    if namespace.get(name) is replace and name not in bound:
                        aliases.append(node)
                    else:
                        raise ValueError("unsupported scope keyword call: " + name)
                continue
            if (isinstance(node.func, ast.Attribute)
                    and not isinstance(node.func.value, ast.Name)
                    and (node.func.attr == "ProofScope"
                         or _scope_keywords(node))):
                # Nested/dynamic receivers have no supported binding resolver.
                # Never tag an omitted possible constructor as resolved.
                raise ValueError("ambiguous nested scope constructor")
            if not (isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)):
                if _scope_keywords(node):
                    raise ValueError("unsupported scope keyword call shape")
                continue
            name = node.func.value.id
            receiver = namespace.get(name)
            if receiver is declarations:
                if name in bound:
                    raise ValueError("shadowed scope declaration alias: " + name)
                target = getattr(declarations, node.func.attr, None)
                if not inspect.isfunction(target):
                    raise ValueError("unresolved scope declaration: " + node.func.attr)
                if _scope_keywords(node):
                    raise ValueError("unsupported scope declaration override: " + name)
                pending.append(target)
            elif (inspect.ismodule(receiver)
                  and vars(receiver).get(node.func.attr) is ProofScope):
                if name in bound:
                    raise ValueError("shadowed qualified scope constructor: " + name)
                aliases.append(node)
            elif node.func.attr == "ProofScope":
                raise ValueError("ambiguous qualified scope constructor: " + name)
            elif _scope_keywords(node):
                if (inspect.ismodule(receiver) and name not in bound
                        and vars(receiver).get(node.func.attr) is replace):
                    aliases.append(node)
                else:
                    raise ValueError("unsupported qualified scope keyword call: " + name)
    return _Sources("\n".join(parts), aliases)


def scope_literals(source, field):
    """Read possible literal declarations, never executed branches or proofs."""
    calls = list(getattr(source, "constructor_aliases", ()))
    for node in ast.walk(ast.parse(textwrap.dedent(source))):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "ProofScope":
                calls.append(node)
            elif (isinstance(node.func, ast.Attribute) and node.func.attr == "ProofScope"
                  and not isinstance(source, _Sources)):
                raise ValueError("qualified scope source requires resolved bindings")
    return {
        keyword.value.value
        for node in calls
        for keyword in node.keywords
        if keyword.arg == field and isinstance(keyword.value, ast.Constant)
        and isinstance(keyword.value.value, str)
    }
