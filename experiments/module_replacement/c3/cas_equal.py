"""Secondary equality check 'is this reply the reference EIF?' for path-B replies: CAS equality of two SymPy texts of the
kernel alphabet, with every Expectation(...) replaced by an opaque symbol keyed by (normalised body, sorted conditioning list).
Only a TRUE answer is conclusive; False means 'not shown equal by this check' (the reply is then read by hand)."""
import signal, sympy as sp
from c3check import kparse
from autoeif.symbols import Expectation


class _TO(Exception):
    pass


def _alarm(*a):
    raise _TO()


def _canon(expr, table):
    def rec(e):
        if isinstance(e, Expectation):
            args = e.args
            body = rec(args[0]); cond = tuple(sorted(str(c) for c in args[1:]))
            body = sp.together(sp.expand(body))
            key = (sp.srepr(body), cond)
            if key not in table:
                table[key] = sp.Symbol(f"__E{len(table)}")
            return table[key]
        if e.args:
            return e.func(*[rec(a) for a in e.args])
        return e
    return rec(expr)


def equal(text_a, text_b, timeout=90):
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(timeout)
    try:
        table = {}
        a = _canon(kparse(text_a), table); b = _canon(kparse(text_b), table)
        d = sp.simplify(sp.together(sp.expand(a - b)))
        return d == 0
    except _TO:
        return None
    except Exception:
        return None
    finally:
        signal.alarm(0)
