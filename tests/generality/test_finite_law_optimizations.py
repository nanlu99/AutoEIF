"""Exact equality with a reference algorithm and work growth for general finite-law optimizations."""
from __future__ import annotations

import copy
import itertools
import json
import time
from fractions import Fraction as F

import pytest

from autoeif import model_compiler as MC
from autoeif import numeric as NUM
from autoeif import pipeline as PL
from autoeif.ir import Add, CondExp, Const, Expectation, Obs
from autoeif.spec import ProblemSpec


def reference_basis(tangent, law):
    """Reference ordered support-indicator Gram--Schmidt, used as an oracle."""
    tangent._check_law(law)
    n = len(law.support)
    out = {}
    for name, proj in tangent.block_projections.items():
        kept, ortho = [], []
        for k in range(n):
            probe = [F(0)] * n
            probe[k] = F(1)
            s = proj(law, probe)
            r = list(s)
            for q in ortho:
                c = MC.inner(law, r, q) / MC.inner(law, q, q)
                r = [a - c * b for a, b in zip(r, q)]
            if MC.inner(law, r, r) == 0:
                continue
            ortho.append(r)
            kept.append((f"{name}:e{k}", s))
        out[name] = kept
    return out


def _law(n, zero=False):
    support = tuple(itertools.product((F(-2), F(4)), map(F, range(n)), (F(0), F(3))))
    weights = [F(0) if zero and i % 5 == 0 else F(1 + i % 7) for i in range(len(support))]
    return NUM.DiscreteLaw(("stratum", "dose", "response"), support,
                           tuple(w / sum(weights) for w in weights), "synthetic")


def _tangent(statuses):
    order = ("stratum", "dose", "response")
    return MC.compile_factorized(order, tuple(MC.Factor(c, order[:j], s)
                                              for j, (c, s) in enumerate(zip(order, statuses))))


@pytest.mark.parametrize("n", (2, 4, 8))
@pytest.mark.parametrize("zero", (False, True))
@pytest.mark.parametrize("statuses", (("unrestricted",) * 3,
                                      ("known", "unrestricted", "unrestricted"),
                                      ("unrestricted", "known", "unrestricted")))
def test_ordered_basis_exactly_matches_reference(n, zero, statuses):
    tangent, law = _tangent(statuses), _law(n, zero)
    assert tangent.block_basis(law) == reference_basis(tangent, law)


def test_unrestricted_basis_work_growth(monkeypatch, tmp_path):
    records = []
    original = MC.inner
    calls = 0

    def count(*args):
        nonlocal calls
        calls += 1
        return original(*args)

    monkeypatch.setattr(MC, "inner", count)
    for n in (2, 4, 8):
        law, tangent = _law(n), _tangent(("unrestricted",) * 3)
        calls = 0
        start = time.monotonic()
        expected = reference_basis(tangent, law)
        reference_s, reference_calls = time.monotonic() - start, calls
        calls = 0
        start = time.monotonic()
        assert tangent.block_basis(law) == expected
        records.append({"support": len(law.support), "reference_seconds": reference_s,
                        "seconds": time.monotonic() - start,
                        "reference_inner_calls": reference_calls, "inner_calls": calls})
        # The reference algorithm performs a growing quadratic number of length-n
        # rational inner products. The unrestricted cell-rank test needs none.
        assert calls == 0
    assert records[-1]["reference_inner_calls"] > 8 * records[0]["reference_inner_calls"]
    (tmp_path / "basis-growth.json").write_text(json.dumps(records, indent=2))
    print(json.dumps({"basis_growth": records}))


def test_parametric_basis_matches_reference_scores():
    order = ("stratum", "dose", "response")
    factors = (MC.Factor(order[0], (), "unrestricted"),
               MC.Factor(order[1], order[:1], "parametric",
                         (("linear", (("dose", 1),)), ("square", (("dose", 2),)))),
               MC.Factor(order[2], order[:2], "known"))
    tangent = MC.compile_factorized(order, factors)
    assert tangent.block_basis(_law(4)) == reference_basis(tangent, _law(4))


@pytest.mark.parametrize("depth", (2, 4, 8))
def test_conditional_cache_does_not_hash_descendant_trees(monkeypatch, depth):
    law = _law(2)
    node = Obs("response")
    for _ in range(depth):
        # Shared descendants make generated dataclass hashing exponential.
        node = CondExp(Add((node, node)), ("stratum",))
    cache = {}
    obs = dict(zip(law.coords, law.support[0]))
    expected = 2 ** depth * NUM.eval_ir(CondExp(Obs("response"), ("stratum",)), obs, law)
    original = CondExp.__hash__
    hashes = 0

    def count(self):
        nonlocal hashes
        hashes += 1
        return original(self)

    monkeypatch.setattr(CondExp, "__hash__", count)
    assert NUM.eval_ir(node, obs, law, cache=cache) == expected
    assert NUM.eval_ir(node, obs, law, cache=cache) == expected
    assert hashes == 0
    # Strong references in cache keys prevent a later temporary node from
    # reusing a dead node's identity. Equal but distinct nodes remain correct.
    twin = copy.deepcopy(node)
    assert NUM.eval_ir(twin, obs, law, cache=cache) == expected
    assert NUM.eval_ir(Expectation(Const(F(7))), {}, law, cache=cache) == 7
    with pytest.raises(ValueError, match="another law"):
        NUM.eval_ir(node, obs, _law(2), cache=cache)


def test_marginal_tables_match_scanning_all_cells_and_laws():
    for law in (_law(2), _law(4, zero=True)):
        table = NUM._FiniteMassTable(law, dict(zip(law.coords, range(3))))
        for names in ((), ("dose",), ("stratum", "dose"), law.coords):
            cells = [dict(zip(names, values)) for values in itertools.product(
                *(sorted({pt[law.coords.index(c)] for pt in law.support}) for c in names))]
            cells.append({c: F(999) for c in names})
            for cell in cells:
                expected = sum((p for pt, p in zip(law.support, law.probs)
                                if all(pt[law.coords.index(c)] == v for c, v in cell.items())), F(0))
                assert table.mass(cell) == expected
                assert table.mass(dict(reversed(tuple(cell.items())))) == expected
        assert len(table.tables) == 4


@pytest.mark.parametrize("kind", ("mean", "ate"))
def test_two_non_g0_public_models_preserve_complete_reports(kind, tmp_path, monkeypatch):
    """Arbitrary coordinate names and nonuniform laws, using the public pipeline."""
    estimand = ({"kind": "mean", "of": "response"} if kind == "mean" else
                {"kind": "ate", "outcome": "response", "treatment": "dose",
                 "covariate": "stratum", "levels": [1, 0]})
    data = {"estimand": estimand, "model": {
        "kind": "factorized", "observation": ["stratum", "dose", "response"],
        "factors": [{"of": c, "given": ["stratum", "dose", "response"][:j],
                     "status": "known" if j == 1 else "unrestricted"}
                    for j, c in enumerate(("stratum", "dose", "response"))]}}
    spec = ProblemSpec.from_dict(data)
    spec.validate()
    actual = PL.run(spec, laws=[_law(2)], artifact_dir=tmp_path,
                    skip_formal=True, skip_continuous=True).to_dict()
    assert actual["numerical_verification"]["status"] == "PASS"
    assert actual["tangent_verification"]["membership"] == "IN_TANGENT"
    monkeypatch.setattr(MC.FactorizedTangent, "block_basis", reference_basis)
    expected = PL.run(spec, laws=[_law(2)], artifact_dir=tmp_path,
                      skip_formal=True, skip_continuous=True).to_dict()
    assert actual == expected


def test_marginal_table_support_work_is_linear_per_subset():
    class Support:
        visits = 0

        def __init__(self, points):
            self.points = points

        def __iter__(self):
            for point in self.points:
                self.visits += 1
                yield point

    class Law:
        pass

    for n in (8, 32, 128):
        law = Law()
        law.support = Support(tuple((F(i),) for i in range(n)))
        law.probs = (F(1, n),) * n
        table = NUM._FiniteMassTable(law, {"index": 0})
        for i in range(n):
            assert table.mass({"index": F(i)}) == F(1, n)
        assert law.support.visits == n  # scanning each queried cell would be n²


@pytest.mark.parametrize("parts_type,coords", [
    (NUM._SMTParts, ("A", "Z", "W", "Y")),
    (NUM._IPSI2Parts, ("X1", "A1", "X2", "A2", "Y")),
])
def test_non_g0_target_mass_paths_match_direct_sums(parts_type, coords):
    support = tuple(itertools.product((F(0), F(1)), repeat=len(coords)))
    total = sum(range(1, len(support) + 1))
    law = NUM.DiscreteLaw(coords, support, tuple(F(i + 1, total) for i in range(len(support))))
    roles = tuple((c, c) for c in coords)
    parts = (parts_type(law, roles) if parts_type is NUM._SMTParts else
             parts_type(law, roles, F(3, 2)))
    for names in (coords[:1], coords[:2], coords[:-1]):
        for values in itertools.product((F(0), F(1), F(9)), repeat=len(names)):
            cell = dict(zip(names, values))
            expected = sum((p for pt, p in zip(law.support, law.probs)
                            if all(pt[coords.index(c)] == v for c, v in cell.items())), F(0))
            actual = parts.mass(**cell) if parts_type is NUM._SMTParts else parts._mass(cell)
            assert actual == expected


@pytest.mark.parametrize("reverse", (False, True))
def test_dag_basis_matches_reference_with_null_parent_cells(reverse):
    law = _law(3)
    support = tuple(reversed(law.support)) if reverse else law.support
    weights = tuple(F((1 if x == -2 else 2) * (a + 1) * (1 if y == 0 else 3))
                    if a != 2 else F(0) for x, a, y in support)
    law = NUM.DiscreteLaw(law.coords, support, tuple(w / sum(weights) for w in weights))
    tangent = MC.compile_factorized(law.coords, (
        MC.Factor("stratum", (), "unrestricted"), MC.Factor("dose", (), "unrestricted"),
        MC.Factor("response", ("stratum",), "unrestricted")), declared_independence=True)
    assert tangent.block_basis(law) == reference_basis(tangent, law)


def test_identity_cache_retains_nodes_until_cache_is_discarded():
    import gc
    import weakref

    law = _law(2)
    node = Expectation(Obs("response"))
    reference = weakref.ref(node)
    cache = {}
    expected = NUM.eval_ir(node, {}, law, cache=cache)
    del node
    gc.collect()
    assert reference() is not None  # no dangling id can be recycled in this cache
    assert NUM.eval_ir(Expectation(Const(F(9))), {}, law, cache=cache) == 9
    assert NUM.eval_ir(reference(), {}, law, cache=cache) == expected
    cache.clear()
    gc.collect()
    assert reference() is None
