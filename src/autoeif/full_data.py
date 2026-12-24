"""Declared full-data models observed through a declared mechanism.

``model.full_data`` is OPTIONAL and additive: a specification without it parses,
serialises and hashes as a specification that never mentioned it. When present it declares

* a finite full-data support ``F``: ``coordinates`` and, per coordinate, its
  exact rational ``support`` levels (``F`` is their Cartesian product);
* a polyhedral model ``M`` inside the probability simplex on ``F``, through a
  small closed vocabulary of ``restrictions``:

  - ``known_marginal``    ``P(of = cell) = prob`` (linear equalities);
  - ``known_conditional`` ``P(of = cell | given = g) = prob``, written as the
    linear equality ``P(of = cell, given = g) - prob * P(given = g) = 0``;
  - ``linear``            ``sum_t coefficient_t * P(cell_t) (==|<=|>=) rhs``
    over partial cells (a partial cell sums the matching full cells), which
    also expresses support restrictions such as monotonicity;
  - ``independence``      ``left ⟂ right | given``: BILINEAR. Membership of a
    law is checked exactly, but it cannot be encoded in a linear program, so
    any LP over it is a relaxation and the identification search becomes
    incomplete unless the relaxation already decides it;
  - ``missing_at_random`` ``indicator ⟂ outcome | given`` on the FULL data (the
    response indicator does not depend on the possibly unobserved outcome):
    the same bilinear restriction under its usual name;

* an ``observation`` mechanism ``K`` onto the declared observed coordinates
  (exactly ``model.observation``) with their declared ``support``:

  - ``{"kind": "coarsening", "map": {observed: <pointwise expression>}}``,
    expressions in the target-program grammar restricted to ``const``,
    ``coord``, ``add``, ``sub``, ``mul``, ``div`` and ``pow`` over full-data
    coordinates;
  - ``{"kind": "coarsening", "table": [{"full": {...}, "observed": {...}}]}``;
  - ``{"kind": "kernel", "table": [{"full": {...}, "observed": [{"cell":
    {...}, "prob": p}, ...]}]}`` with each row a probability vector.

Validation is strict and refuses (never repairs): a non-total or multi-valued
coarsening, an image outside the observed support, a kernel row that is
negative or does not sum to 1, and any reference to an undeclared coordinate
or level raise :class:`autoeif.spec.SpecError`. Nothing here decides
identification; see :mod:`autoeif.adjudication`.
"""
from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .spec import _COMMENT, SpecError, _ident, _rational
from .target import Node, TargetError, parse_program

__all__ = [
    "FullDataModel", "LinearRow", "Restriction", "ObservationMechanism",
    "RESTRICTION_KINDS", "BILINEAR_RESTRICTION_KINDS",
    "MAX_FULL_DATA_CELLS", "model_is_empty", "parse_full_data",
]

#: Resource limit on the enumerated full-data support (not a mathematical limit).
MAX_FULL_DATA_CELLS = 4096
#: Resource limit on the enumerated observed support.
MAX_OBSERVED_CELLS = 4096

RESTRICTION_KINDS = ("known_marginal", "known_conditional", "linear", "independence",
                     "missing_at_random")
#: Search-only: membership is exact, but the LP sees only their linear relaxation.
BILINEAR_RESTRICTION_KINDS = ("independence", "missing_at_random")
_POINTWISE_OPS = frozenset({"const", "coord", "add", "sub", "mul", "div", "pow"})

Cell = Tuple[Fraction, ...]


def _text(value: Fraction) -> str:
    return str(value)


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


@dataclass(frozen=True)
class LinearRow:
    """``sum_f coefficients[f] * p_f (relation) rhs`` over the full-data cells."""

    coefficients: Tuple[Fraction, ...]
    relation: str  # "==" or "<="
    rhs: Fraction

    def holds(self, masses: Sequence[Fraction]) -> bool:
        total = sum((c * m for c, m in zip(self.coefficients, masses) if c), Fraction(0))
        return total == self.rhs if self.relation == "==" else total <= self.rhs


@dataclass(frozen=True)
class Restriction:
    kind: str
    rows: Tuple[LinearRow, ...] = ()
    left: Tuple[str, ...] = ()
    right: Tuple[str, ...] = ()
    given: Tuple[str, ...] = ()
    canonical: str = ""

    @property
    def bilinear(self) -> bool:
        return self.kind in BILINEAR_RESTRICTION_KINDS

    def to_dict(self) -> Dict[str, Any]:
        return json.loads(self.canonical)


@dataclass(frozen=True)
class ObservationMechanism:
    kind: str                                   # "coarsening" | "kernel"
    coordinates: Tuple[str, ...]                # observed coordinates, model.observation order
    support: Tuple[Tuple[Fraction, ...], ...]   # per observed coordinate
    #: For each full-data cell (in ``FullDataModel.cells`` order), the observed
    #: cells it reaches with their probabilities (zero entries omitted, sorted).
    kernel: Tuple[Tuple[Tuple[Cell, Fraction], ...], ...]
    canonical: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return json.loads(self.canonical)


@dataclass(frozen=True)
class FullDataModel:
    coordinates: Tuple[str, ...]
    support: Tuple[Tuple[Fraction, ...], ...]
    cells: Tuple[Cell, ...]
    restrictions: Tuple[Restriction, ...]
    observation: ObservationMechanism
    canonical: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """The canonical declaration; :func:`parse_full_data` accepts it back."""
        return json.loads(self.canonical)

    @property
    def has_bilinear(self) -> bool:
        return any(r.bilinear for r in self.restrictions)

    def linear_rows(self) -> Tuple[LinearRow, ...]:
        return tuple(row for r in self.restrictions for row in r.rows)

    def image_cells(self) -> Tuple[Cell, ...]:
        return tuple(sorted({o for row in self.observation.kernel for o, _ in row}))

    def observe(self, masses: Sequence[Fraction]) -> Dict[Cell, Fraction]:
        """``K p`` exactly, as a mapping over observed cells (zeros omitted)."""
        out: Dict[Cell, Fraction] = {}
        for row, mass in zip(self.observation.kernel, masses):
            if not mass:
                continue
            for cell, prob in row:
                out[cell] = out.get(cell, Fraction(0)) + prob * mass
        return {cell: value for cell, value in sorted(out.items()) if value != 0}

    def kernel_rows(self) -> Tuple[Tuple[Cell, Tuple[Fraction, ...]], ...]:
        """``(o, K[o, .])`` for every observed cell in the image."""
        index = {cell: i for i, cell in enumerate(self.image_cells())}
        rows = [[Fraction(0)] * len(self.cells) for _ in index]
        for f, row in enumerate(self.observation.kernel):
            for cell, prob in row:
                rows[index[cell]][f] += prob
        return tuple((cell, tuple(rows[i])) for cell, i in index.items())

    def is_identity(self) -> bool:
        """A coarsening that copies every full-data coordinate to the observed
        coordinate of the same name, over the same support."""
        obs = self.observation
        if obs.kind != "coarsening" or set(obs.coordinates) != set(self.coordinates):
            return False
        positions = [self.coordinates.index(name) for name in obs.coordinates]
        if any(set(obs.support[j]) != set(self.support[positions[j]])
               for j in range(len(positions))):
            return False
        for cell, row in zip(self.cells, obs.kernel):
            if row != ((tuple(cell[p] for p in positions), Fraction(1)),):
                return False
        return True

    def is_injective(self) -> bool:
        """A deterministic mechanism sending distinct full-data cells to
        distinct observed cells: ``K p`` then determines ``p`` (each observed
        mass is the mass of its unique preimage), so every functional of the
        full-data law is a functional of the observed law."""
        images = []
        for row in self.observation.kernel:
            if len(row) != 1 or row[0][1] != 1:
                return False
            images.append(row[0][0])
        return len(set(images)) == len(images)

    def membership_failures(self, masses: Sequence[Fraction]) -> List[str]:
        """Exact membership of a full-data law in ``M``; empty means a member."""
        failures: List[str] = []
        if len(masses) != len(self.cells):
            return ["the law does not list one mass per full-data cell"]
        if any(m < 0 for m in masses):
            failures.append("negative mass")
        if sum(masses, Fraction(0)) != 1:
            failures.append("masses do not sum to 1")
        for i, restriction in enumerate(self.restrictions):
            if restriction.bilinear:
                if not self._independent(masses, restriction):
                    failures.append(f"restriction {i} ({restriction.kind}) fails")
            elif not all(row.holds(masses) for row in restriction.rows):
                failures.append(f"restriction {i} ({restriction.kind}) fails")
        return failures

    def _marginal(self, masses: Sequence[Fraction], names: Sequence[str]) -> Dict[Cell, Fraction]:
        positions = [self.coordinates.index(n) for n in names]
        out: Dict[Cell, Fraction] = {}
        for cell, mass in zip(self.cells, masses):
            key = tuple(cell[p] for p in positions)
            out[key] = out.get(key, Fraction(0)) + mass
        return out

    def _independent(self, masses: Sequence[Fraction], r: Restriction) -> bool:
        joint = self._marginal(masses, r.left + r.right + r.given)
        left = self._marginal(masses, r.left + r.given)
        right = self._marginal(masses, r.right + r.given)
        given = self._marginal(masses, r.given)
        nl, nr = len(r.left), len(r.right)
        for key, value in joint.items():
            lk, rk, gk = key[:nl], key[nl:nl + nr], key[nl + nr:]
            if value * given.get(gk, Fraction(0)) != left[lk + gk] * right[rk + gk]:
                return False
        return True


# ---------------------------------------------------------------------------
# parsing
# ---------------------------------------------------------------------------
def _fields(value: Any, where: str, required: Sequence[str], optional: Sequence[str] = ()):
    if not isinstance(value, Mapping):
        raise SpecError(f"{where} must be a mapping")
    unknown = set(value) - set(required) - set(optional) - {_COMMENT}
    if unknown:
        raise SpecError(f"unknown fields in {where}: {sorted(unknown)}")
    missing = [name for name in required if name not in value]
    if missing:
        raise SpecError(f"{where} requires {missing}")
    return value


def _names(value: Any, where: str, declared: Sequence[str], *, nonempty: bool = True
           ) -> Tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise SpecError(f"{where} must be a list of coordinate names")
    names = tuple(_ident(v, f"{where}[]") for v in value)
    if nonempty and not names:
        raise SpecError(f"{where} must name at least one coordinate")
    if len(set(names)) != len(names):
        raise SpecError(f"{where} contains duplicates")
    undeclared = [n for n in names if n not in declared]
    if undeclared:
        raise SpecError(f"{where} references undeclared coordinate(s) {undeclared}; "
                        f"declared: {list(declared)}")
    return names


def _levels(value: Any, where: str) -> Tuple[Fraction, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise SpecError(f"{where} must be a non-empty list of exact levels")
    levels = tuple(_rational(v, f"{where}[]") for v in value)
    if len(set(levels)) != len(levels):
        raise SpecError(f"{where} contains duplicate levels")
    return levels


def _support(value: Any, where: str, names: Sequence[str]) -> Tuple[Tuple[Fraction, ...], ...]:
    if not isinstance(value, Mapping):
        raise SpecError(f"{where} must map each coordinate to its list of levels")
    keys = set(value) - {_COMMENT}
    if keys != set(names):
        extra = sorted(keys - set(names))
        missing = sorted(set(names) - keys)
        raise SpecError(f"{where} must declare exactly the coordinates {list(names)}"
                        + (f"; undeclared coordinate(s) {extra}" if extra else "")
                        + (f"; missing {missing}" if missing else ""))
    return tuple(_levels(value[n], f"{where}.{n}") for n in names)


def _cell(value: Any, where: str, names: Sequence[str], support: Mapping[str, Sequence[Fraction]],
          *, exact: Optional[Sequence[str]] = None) -> Dict[str, Fraction]:
    """A (partial) cell ``{coordinate: level}``; ``exact`` demands those keys."""
    if not isinstance(value, Mapping) or not value:
        raise SpecError(f"{where} must be a non-empty mapping {{coordinate: level}}")
    out: Dict[str, Fraction] = {}
    for key, level in value.items():
        if key not in names:
            raise SpecError(f"{where} references undeclared coordinate {key!r}")
        parsed = _rational(level, f"{where}.{key}")
        if parsed not in support[key]:
            raise SpecError(f"{where}.{key}={parsed} is outside the declared support "
                            f"{[str(v) for v in support[key]]}")
        out[key] = parsed
    if exact is not None and set(out) != set(exact):
        raise SpecError(f"{where} must assign exactly the coordinates {list(exact)}")
    return out


def _cell_record(cell: Mapping[str, Fraction]) -> Dict[str, str]:
    return {k: _text(v) for k, v in sorted(cell.items())}


def _probability(value: Any, where: str) -> Fraction:
    prob = _rational(value, where)
    if prob < 0 or prob > 1:
        raise SpecError(f"{where} must be a probability in [0, 1], got {prob}")
    return prob


def _matches(cell: Cell, positions: Mapping[str, int], partial: Mapping[str, Fraction]) -> bool:
    return all(cell[positions[k]] == v for k, v in partial.items())


def _restriction(value: Any, where: str, names: Tuple[str, ...],
                 support: Mapping[str, Sequence[Fraction]], cells: Tuple[Cell, ...]) -> Restriction:
    if not isinstance(value, Mapping):
        raise SpecError(f"{where} must be a mapping with a 'kind'")
    kind = value.get("kind")
    if kind not in RESTRICTION_KINDS:
        raise SpecError(f"{where}.kind must be one of {list(RESTRICTION_KINDS)}; got {kind!r}")
    positions = {n: i for i, n in enumerate(names)}
    n_cells = len(cells)

    def indicator(partial: Mapping[str, Fraction]) -> List[Fraction]:
        return [Fraction(1) if _matches(c, positions, partial) else Fraction(0) for c in cells]

    if kind == "independence":
        _fields(value, where, ("kind", "left", "right"), ("given",))
        left = _names(value["left"], f"{where}.left", names)
        right = _names(value["right"], f"{where}.right", names)
        given = _names(value.get("given", []), f"{where}.given", names, nonempty=False)
        if (set(left) & set(right)) or (set(left) & set(given)) or (set(right) & set(given)):
            raise SpecError(f"{where}: left, right and given must be disjoint")
        record = {"kind": kind, "left": list(left), "right": list(right), "given": list(given)}
        return Restriction(kind, (), left, right, given, _json(record))
    if kind == "missing_at_random":
        _fields(value, where, ("kind", "indicator", "outcome"), ("given",))
        response = _ident(value["indicator"], f"{where}.indicator")
        outcome = _ident(value["outcome"], f"{where}.outcome")
        both = _names([response, outcome], f"{where} (indicator, outcome)", names)
        given = _names(value.get("given", []), f"{where}.given", names, nonempty=False)
        if set(both) & set(given):
            raise SpecError(f"{where}: indicator, outcome and given must be disjoint")
        record = {"kind": kind, "indicator": response, "outcome": outcome,
                  "given": list(given)}
        return Restriction(kind, (), (response,), (outcome,), given, _json(record))
    if kind == "known_marginal":
        _fields(value, where, ("kind", "of", "table"))
        of = _names(value["of"], f"{where}.of", names)
        table = value["table"]
        if not isinstance(table, (list, tuple)) or not table:
            raise SpecError(f"{where}.table must be a non-empty list of {{cell, prob}} rows")
        rows: List[LinearRow] = []
        seen: set = set()
        total = Fraction(0)
        entries = []
        for i, entry in enumerate(table):
            ew = f"{where}.table[{i}]"
            _fields(entry, ew, ("cell", "prob"))
            cell = _cell(entry["cell"], f"{ew}.cell", names, support, exact=of)
            key = tuple(cell[n] for n in of)
            if key in seen:
                raise SpecError(f"{ew} repeats a cell")
            seen.add(key)
            prob = _probability(entry["prob"], f"{ew}.prob")
            total += prob
            rows.append(LinearRow(tuple(indicator(cell)), "==", prob))
            entries.append({"cell": _cell_record(cell), "prob": _text(prob)})
        complete = len(seen) == _count(of, support)
        if total > 1 or (complete and total != 1):
            raise SpecError(f"{where}: the declared probabilities sum to {total}, which is "
                            + ("not 1 although every cell is listed" if complete else "above 1"))
        record = {"kind": kind, "of": list(of), "table": entries}
        return Restriction(kind, tuple(rows), canonical=_json(record))
    if kind == "known_conditional":
        _fields(value, where, ("kind", "of", "given", "table"))
        of = _names(value["of"], f"{where}.of", names)
        given = _names(value["given"], f"{where}.given", names)
        if set(of) & set(given):
            raise SpecError(f"{where}: 'of' and 'given' must be disjoint")
        table = value["table"]
        if not isinstance(table, (list, tuple)) or not table:
            raise SpecError(f"{where}.table must be a non-empty list of {{given, cell, prob}} rows")
        rows = []
        seen = set()
        totals: Dict[Tuple[Fraction, ...], Tuple[Fraction, int]] = {}
        entries = []
        for i, entry in enumerate(table):
            ew = f"{where}.table[{i}]"
            _fields(entry, ew, ("given", "cell", "prob"))
            g = _cell(entry["given"], f"{ew}.given", names, support, exact=given)
            cell = _cell(entry["cell"], f"{ew}.cell", names, support, exact=of)
            gk = tuple(g[n] for n in given)
            pair_key = (gk, tuple(cell[n] for n in of))
            if pair_key in seen:
                raise SpecError(f"{ew} repeats a (given, cell) pair")
            seen.add(pair_key)
            prob = _probability(entry["prob"], f"{ew}.prob")
            subtotal, count = totals.get(gk, (Fraction(0), 0))
            totals[gk] = (subtotal + prob, count + 1)
            joint = indicator({**g, **cell})
            margin = indicator(g)
            rows.append(LinearRow(tuple(a - prob * b for a, b in zip(joint, margin)), "==",
                                  Fraction(0)))
            entries.append({"given": _cell_record(g), "cell": _cell_record(cell),
                            "prob": _text(prob)})
        n_of = _count(of, support)
        for gk, (subtotal, count) in totals.items():
            if subtotal > 1 or (count == n_of and subtotal != 1):
                raise SpecError(f"{where}: conditional probabilities given {list(map(str, gk))} "
                                f"sum to {subtotal}")
        record = {"kind": kind, "of": list(of), "given": list(given), "table": entries}
        return Restriction(kind, tuple(rows), canonical=_json(record))
    # linear
    _fields(value, where, ("kind", "terms", "relation", "rhs"))
    terms = value["terms"]
    if not isinstance(terms, (list, tuple)) or not terms:
        raise SpecError(f"{where}.terms must be a non-empty list of {{cell, coefficient}}")
    relation = value["relation"]
    if relation not in ("==", "<=", ">="):
        raise SpecError(f"{where}.relation must be '==', '<=' or '>='; got {relation!r}")
    rhs = _rational(value["rhs"], f"{where}.rhs")
    coefficients = [Fraction(0)] * n_cells
    entries = []
    for i, term in enumerate(terms):
        tw = f"{where}.terms[{i}]"
        _fields(term, tw, ("cell", "coefficient"))
        cell = _cell(term["cell"], f"{tw}.cell", names, support)
        coefficient = _rational(term["coefficient"], f"{tw}.coefficient")
        for f, ind in enumerate(indicator(cell)):
            if ind:
                coefficients[f] += coefficient
        entries.append({"cell": _cell_record(cell), "coefficient": _text(coefficient)})
    if not any(coefficients):
        raise SpecError(f"{where} has no effect on any full-data cell (all coefficients cancel)")
    record = {"kind": kind, "terms": entries, "relation": relation, "rhs": _text(rhs)}
    if relation == ">=":
        row = LinearRow(tuple(-c for c in coefficients), "<=", -rhs)
    else:
        row = LinearRow(tuple(coefficients), relation, rhs)
    return Restriction(kind, (row,), canonical=_json(record))


def _count(names: Sequence[str], support: Mapping[str, Sequence[Fraction]]) -> int:
    total = 1
    for n in names:
        total *= len(support[n])
    return total


def _pointwise(node: Node, scope: Mapping[str, Fraction]) -> Fraction:
    """Exact pointwise evaluation of the restricted map grammar."""
    if node.op == "const":
        return node.value
    if node.op == "coord":
        return scope[node.name]
    values = [_pointwise(arg, scope) for arg in node.args]
    if node.op == "add":
        return sum(values, Fraction(0))
    if node.op == "sub":
        return values[0] - values[1]
    if node.op == "mul":
        out = Fraction(1)
        for v in values:
            out *= v
        return out
    if node.op == "div":
        return values[0] / values[1]   # ZeroDivisionError is reported by the caller
    if node.op == "pow":
        return values[0] ** node.power
    raise SpecError(f"operator {node.op!r} is not allowed in an observation map")


def _check_pointwise(node: Node, where: str, names: Sequence[str]) -> None:
    if node.op not in _POINTWISE_OPS:
        raise SpecError(f"{where}: operator {node.op!r} is not allowed in an observation map "
                        f"(allowed: {sorted(_POINTWISE_OPS)})")
    if node.op == "coord" and node.name not in names:
        raise SpecError(f"{where} references undeclared full-data coordinate {node.name!r}")
    if node.op in ("sub",) and len(node.args) != 2:
        raise SpecError(f"{where}: 'sub' takes exactly two arguments")
    if node.op == "div" and len(node.args) != 2:
        raise SpecError(f"{where}: 'div' takes exactly two arguments")
    if node.op in ("add", "mul") and not node.args:
        raise SpecError(f"{where}: '{node.op}' needs at least one argument")
    for arg in node.args:
        _check_pointwise(arg, where, names)


def _describe_cell(names: Sequence[str], cell: Cell) -> str:
    return "{" + ", ".join(f"{n}={v}" for n, v in zip(names, cell)) + "}"


def _observation(value: Any, where: str, names: Tuple[str, ...],
                 support_map: Mapping[str, Sequence[Fraction]], cells: Tuple[Cell, ...],
                 observed: Tuple[str, ...]) -> ObservationMechanism:
    if not isinstance(value, Mapping):
        raise SpecError(f"{where} must be a mapping with a 'kind'")
    kind = value.get("kind")
    if kind not in ("coarsening", "kernel"):
        raise SpecError(f"{where}.kind must be 'coarsening' or 'kernel'; got {kind!r}")
    if kind == "coarsening":
        if ("map" in value) == ("table" in value):
            raise SpecError(f"{where} (coarsening) requires exactly one of 'map' or 'table'")
        _fields(value, where, ("kind", "support"), ("map", "table"))
    else:
        _fields(value, where, ("kind", "support", "table"))
    obs_support = _support(value["support"], f"{where}.support", observed)
    obs_support_map = dict(zip(observed, obs_support))
    if _count(observed, obs_support_map) > MAX_OBSERVED_CELLS:
        raise SpecError(f"{where}.support exceeds the {MAX_OBSERVED_CELLS}-cell resource limit")
    record: Dict[str, Any] = {"kind": kind,
                              "support": {n: [_text(v) for v in lv]
                                          for n, lv in zip(observed, obs_support)}}
    kernel: List[Tuple[Tuple[Cell, Fraction], ...]] = []
    if kind == "coarsening" and "map" in value:
        mapping = value["map"]
        if not isinstance(mapping, Mapping):
            raise SpecError(f"{where}.map must map each observed coordinate to an expression")
        keys = set(mapping) - {_COMMENT}
        if keys != set(observed):
            raise SpecError(f"{where}.map must define exactly the observed coordinates "
                            f"{list(observed)}; got {sorted(keys)}")
        nodes: Dict[str, Node] = {}
        for name in observed:
            try:
                program = parse_program({"version": 1, "definitions": {}, "body": mapping[name]})
            except TargetError as exc:
                raise SpecError(f"{where}.map.{name}: {exc}") from exc
            _check_pointwise(program.body, f"{where}.map.{name}", names)
            nodes[name] = program.body
        for cell in cells:
            scope = dict(zip(names, cell))
            image = []
            for name in observed:
                try:
                    level = _pointwise(nodes[name], scope)
                except ZeroDivisionError:
                    raise SpecError(
                        f"{where}.map.{name} is not total: it divides by zero at the "
                        f"full-data cell {_describe_cell(names, cell)}") from None
                if level not in obs_support_map[name]:
                    raise SpecError(
                        f"{where}.map.{name} maps the full-data cell "
                        f"{_describe_cell(names, cell)} to {level}, outside the observed "
                        f"support {[str(v) for v in obs_support_map[name]]}")
                image.append(level)
            kernel.append(((tuple(image), Fraction(1)),))
        record["map"] = {name: nodes[name].to_dict() for name in observed}
    else:
        table = value["table"]
        if not isinstance(table, (list, tuple)) or not table:
            raise SpecError(f"{where}.table must be a non-empty list of rows")
        rows: Dict[Cell, Tuple[Tuple[Cell, Fraction], ...]] = {}
        for i, entry in enumerate(table):
            ew = f"{where}.table[{i}]"
            _fields(entry, ew, ("full", "observed"))
            full = _cell(entry["full"], f"{ew}.full", names, support_map, exact=names)
            key = tuple(full[n] for n in names)
            if kind == "coarsening":
                obs_cell = _cell(entry["observed"], f"{ew}.observed", observed,
                                 obs_support_map, exact=observed)
                row: Tuple[Tuple[Cell, Fraction], ...] = (
                    (tuple(obs_cell[n] for n in observed), Fraction(1)),)
            else:
                outcomes = entry["observed"]
                if not isinstance(outcomes, (list, tuple)) or not outcomes:
                    raise SpecError(f"{ew}.observed must be a non-empty list of {{cell, prob}}")
                acc: Dict[Cell, Fraction] = {}
                total = Fraction(0)
                for j, outcome in enumerate(outcomes):
                    ow = f"{ew}.observed[{j}]"
                    _fields(outcome, ow, ("cell", "prob"))
                    obs_cell = _cell(outcome["cell"], f"{ow}.cell", observed, obs_support_map,
                                     exact=observed)
                    ok = tuple(obs_cell[n] for n in observed)
                    if ok in acc:
                        raise SpecError(f"{ow} repeats an observed cell within one kernel row")
                    prob = _rational(outcome["prob"], f"{ow}.prob")
                    if prob < 0:
                        raise SpecError(f"{ow}.prob is negative ({prob}); a kernel row must be "
                                        f"a probability vector")
                    acc[ok] = prob
                    total += prob
                if total != 1:
                    raise SpecError(f"{ew}: kernel row for the full-data cell "
                                    f"{_describe_cell(names, key)} sums to {total}, not 1")
                row = tuple(sorted((c, p) for c, p in acc.items() if p))
            if key in rows:
                if rows[key] != row:
                    raise SpecError(f"{ew}: the observation is multi-valued at the full-data "
                                    f"cell {_describe_cell(names, key)}")
                raise SpecError(f"{ew} repeats the full-data cell {_describe_cell(names, key)}")
            rows[key] = row
        missing = [c for c in cells if c not in rows]
        if missing:
            raise SpecError(f"{where}.table is not total: no observation is declared for the "
                            f"full-data cell {_describe_cell(names, missing[0])}"
                            + (f" (and {len(missing) - 1} more)" if len(missing) > 1 else ""))
        kernel = [rows[c] for c in cells]
        record["table"] = [
            {"full": {n: _text(v) for n, v in zip(names, c)},
             "observed": ({n: _text(v) for n, v in zip(observed, rows[c][0][0])}
                          if kind == "coarsening" else
                          [{"cell": {n: _text(v) for n, v in zip(observed, oc)},
                            "prob": _text(p)} for oc, p in rows[c]])}
            for c in cells]
    return ObservationMechanism(kind, observed, obs_support, tuple(kernel), _json(record))


def parse_full_data(value: Any, observation: Sequence[str]) -> FullDataModel:
    """Parse and validate ``model.full_data`` against ``model.observation``."""
    where = "model.full_data"
    _fields(value, where, ("coordinates", "support", "observation"), ("restrictions",))
    raw_names = value["coordinates"]
    if not isinstance(raw_names, (list, tuple)) or not raw_names:
        raise SpecError(f"{where}.coordinates must be a non-empty list of coordinate names")
    names = tuple(_ident(v, f"{where}.coordinates[]") for v in raw_names)
    if len(set(names)) != len(names):
        raise SpecError(f"{where}.coordinates contains duplicates")
    support = _support(value["support"], f"{where}.support", names)
    support_map = dict(zip(names, support))
    if _count(names, support_map) > MAX_FULL_DATA_CELLS:
        raise SpecError(f"{where}.support exceeds the {MAX_FULL_DATA_CELLS}-cell resource limit")
    cells: Tuple[Cell, ...] = tuple(itertools.product(*support))
    raw_restrictions = value.get("restrictions", [])
    if not isinstance(raw_restrictions, (list, tuple)):
        raise SpecError(f"{where}.restrictions must be a list")
    restrictions = tuple(_restriction(r, f"{where}.restrictions[{i}]", names, support_map, cells)
                         for i, r in enumerate(raw_restrictions))
    if len({r.canonical for r in restrictions}) != len(restrictions):
        raise SpecError(f"{where}.restrictions repeats a restriction")
    observed = tuple(observation)
    mechanism = _observation(value["observation"], f"{where}.observation", names, support_map,
                             cells, observed)
    record = {"coordinates": list(names),
              "support": {n: [_text(v) for v in lv] for n, lv in zip(names, support)},
              "restrictions": [r.to_dict() for r in restrictions],
              "observation": mechanism.to_dict()}
    return FullDataModel(names, support, cells, restrictions, mechanism, _json(record))


def model_is_empty(full: FullDataModel) -> bool:
    """Whether the LINEAR part of the declared model admits no law (exact LP).

    A bilinear restriction is not encoded, so a non-empty answer is about the
    linear relaxation; an empty relaxation is an empty model."""
    from .exact_lp import INFEASIBLE, LPResourceLimit, maximize

    n = len(full.cells)
    eq: List[Tuple[Tuple[Fraction, ...], Fraction]] = [((Fraction(1),) * n, Fraction(1))]
    le: List[Tuple[Tuple[Fraction, ...], Fraction]] = []
    for row in full.linear_rows():
        (eq if row.relation == "==" else le).append((row.coefficients, row.rhs))
    try:
        return maximize([Fraction(0)] * n, eq=eq, le=le).status == INFEASIBLE
    except LPResourceLimit:
        return False
