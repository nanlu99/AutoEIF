"""Source inventory follows calls, never comments, unrelated scopes or execution."""
from dataclasses import replace
from types import ModuleType, SimpleNamespace

import pytest
from _scope_sources import scope_literals, scope_sources

import autoeif.formal.scope
from autoeif.formal import scope as real_scope
from autoeif.formal.scope import ProofScope


def _alpha_scope():
    raise AssertionError("source inventory executed a constructor")
    return ProofScope(candidate_membership='PROVED', functional_derivative_lean='NONE')


def _beta_scope():
    raise AssertionError("source inventory executed a constructor")
    return ProofScope(candidate_representation="PROVED",
                      functional_derivative_lean="PROVED_NAMED_PATH_CLASS")


_decls = SimpleNamespace(alpha=_alpha_scope, beta=_beta_scope)
SCOPES = ModuleType("inventory_module_alias")
SCOPES.RealScope = ProofScope
CONSTRUCTORS = (ProofScope,)


class FirstStructure:
    def generate(self):
        return _decls.alpha()


class SecondStructure:
    def generate(self, condition):
        if condition:
            return _decls.beta()
        return _decls.alpha()


class UnknownStructure:
    def generate(self):
        return _decls.missing()


class EmbeddedSource:
    def generate(self):
        statement = """
theorem at_column_zero : True := True.intro
"""
        return statement, _decls.alpha()


class QualifiedConstructor:
    def generate(self):
        return real_scope.ProofScope(functional_derivative_lean="PROVED_NAMED_PATH_CLASS")


class ShadowedDeclaration:
    def generate(self):
        _decls = SimpleNamespace(beta=_alpha_scope)
        return _decls.beta()


class ParameterDeclaration:
    def generate(self, _decls):
        return _decls.beta()


class ParameterConstructor:
    def generate(self, ProofScope):
        return ProofScope(functional_derivative_lean="PROVED_NAMED_PATH_CLASS")


class UnknownConstructor:
    def generate(self):
        local = SimpleNamespace(ProofScope=ProofScope)
        return local.ProofScope(functional_derivative_lean="PROVED_NAMED_PATH_CLASS")


class FullyQualifiedConstructor:
    def generate(self):
        return autoeif.formal.scope.ProofScope(
            functional_derivative_lean="PROVED_NAMED_PATH_CLASS")


class ModuleConstructorAlias:
    def generate(self):
        return SCOPES.RealScope(functional_derivative_lean="PROVED_NAMED_PATH_CLASS")


class NestedUnknownConstructor:
    def generate(self):
        unknown = SimpleNamespace(inner=SimpleNamespace(ProofScope=ProofScope))
        return unknown.inner.ProofScope(functional_derivative_lean="PROVED_NAMED_PATH_CLASS")


class LocalConstructorAlias:
    def generate(self):
        constructor = ProofScope
        return constructor(functional_derivative_lean="PROVED_NAMED_PATH_CLASS")


class UnknownQualifiedAlias:
    def generate(self, module):
        return module.RealScope(functional_derivative_lean="PROVED_NAMED_PATH_CLASS")


class DeclaredScopeReplacement:
    def generate(self):
        return replace(ProofScope(), functional_derivative_lean="PROVED_NAMED_PATH_CLASS")


class SubscriptConstructor:
    def generate(self):
        return CONSTRUCTORS[0](functional_derivative_lean="PROVED_NAMED_PATH_CLASS")


class LambdaConstructor:
    def generate(self):
        return (lambda **kwargs: ProofScope(**kwargs))(
            functional_derivative_lean="PROVED_NAMED_PATH_CLASS")


class ConditionalConstructor:
    def generate(self):
        return (ProofScope if True else ProofScope)(
            functional_derivative_lean="PROVED_NAMED_PATH_CLASS")


def _constructor_factory():
    raise AssertionError("source inventory executed a factory")


class FactoryConstructor:
    def generate(self):
        return _constructor_factory()(functional_derivative_lean="PROVED_NAMED_PATH_CLASS")


class GlobalDeclarationAssignment:
    def generate(self):
        global _decls
        _decls = SimpleNamespace(beta=_alpha_scope)
        return _decls.beta()


class DeclarationAttributeAssignment:
    def generate(self):
        _decls.beta = _alpha_scope
        return _decls.beta()


@pytest.mark.parametrize("structure", [
    SubscriptConstructor, LambdaConstructor, ConditionalConstructor, FactoryConstructor])
def test_unsupported_constructor_call_shapes_refuse_literal_scope_fields(structure):
    with pytest.raises(ValueError, match="unsupported scope keyword call shape"):
        scope_sources(structure, declarations=_decls)


@pytest.mark.parametrize("structure", [
    GlobalDeclarationAssignment, DeclarationAttributeAssignment])
def test_written_global_declaration_bindings_are_not_assumed_stable(structure):
    with pytest.raises(ValueError, match="shadowed scope declaration alias"):
        scope_sources(structure, declarations=_decls)


@pytest.mark.parametrize("structure", [LocalConstructorAlias, UnknownQualifiedAlias])
def test_unresolved_literal_scope_keyword_call_cannot_silently_disappear(structure):
    with pytest.raises(ValueError, match="unsupported.*scope keyword call"):
        scope_sources(structure, declarations=_decls)


def test_known_dataclass_scope_replacement_literals_remain_visible():
    source = scope_sources(DeclaredScopeReplacement, declarations=_decls)
    assert scope_literals(source, "functional_derivative_lean") == {"PROVED_NAMED_PATH_CLASS"}


def test_actual_module_constructor_alias_is_resolved_by_identity():
    source = scope_sources(ModuleConstructorAlias, declarations=_decls)
    assert scope_literals(source, "functional_derivative_lean") == {"PROVED_NAMED_PATH_CLASS"}


@pytest.mark.parametrize("structure", [FullyQualifiedConstructor, NestedUnknownConstructor])
def test_nested_constructor_paths_are_explicitly_unsupported(structure):
    with pytest.raises(ValueError, match="ambiguous nested scope constructor"):
        scope_sources(structure, declarations=_decls)


def test_qualified_real_scope_constructor_is_resolved():
    source = scope_sources(QualifiedConstructor, declarations=_decls)
    assert scope_literals(source, "functional_derivative_lean") == {"PROVED_NAMED_PATH_CLASS"}


@pytest.mark.parametrize("structure", [
    ShadowedDeclaration, ParameterDeclaration, ParameterConstructor, UnknownConstructor])
def test_shadowed_or_ambiguous_bindings_are_refused(structure):
    with pytest.raises(ValueError, match="shadowed|ambiguous"):
        scope_sources(structure, declarations=_decls)


def test_qualified_string_without_binding_context_is_refused():
    with pytest.raises(ValueError, match="requires resolved bindings"):
        scope_literals('unknown.ProofScope(functional_derivative_lean="PROVED")',
                       "functional_derivative_lean")


def test_delegated_method_preserves_column_zero_embedded_source():
    source = scope_sources(EmbeddedSource.generate, declarations=_decls)
    assert "theorem at_column_zero" in source
    assert scope_literals(source, "candidate_membership") == {"PROVED"}
    assert scope_literals(source, "functional_derivative_lean") == {"NONE"}


def test_only_actual_calls_are_followed_without_execution():
    source = scope_sources(FirstStructure, declarations=_decls)
    assert scope_literals(source, "functional_derivative_lean") == {"NONE"}
    assert scope_literals(source, "candidate_representation") == set()


def test_multiple_branches_and_quote_styles_are_preserved():
    source = scope_sources(SecondStructure, declarations=_decls)
    assert scope_literals(source, "functional_derivative_lean") == {
        "NONE", "PROVED_NAMED_PATH_CLASS"}
    assert scope_literals(source, "candidate_membership") == {"PROVED"}


def test_unresolved_qualified_declaration_fails_closed():
    with pytest.raises(ValueError, match="unresolved scope declaration: missing"):
        scope_sources(UnknownStructure, declarations=_decls)


def test_prose_comments_and_unrelated_keyword_calls_do_not_declare_scope():
    source = """
# ProofScope(candidate_membership='PROVED')
doc = "ProofScope(candidate_membership='PROVED')"
other(candidate_membership="PROVED")
ProofScope(candidate_membership=dynamic)
"""
    assert scope_literals(source, "candidate_membership") == set()


@pytest.mark.parametrize("field", ["candidate_membership", "functional_derivative_lean"])
def test_literal_mutation_changes_the_inventory(field):
    original = f"ProofScope({field}='PROVED')"
    mutated = original.replace("'PROVED'", "'NONE'")
    assert scope_literals(original, field) == {"PROVED"}
    assert scope_literals(mutated, field) == {"NONE"}
