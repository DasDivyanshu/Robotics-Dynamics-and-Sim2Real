"""Independent SymPy derivation of the equations of motion from T and V.

Nothing here is copied from the closed forms: COM positions -> T, V -> Euler-Lagrange.
Used by tests/validation to check the hand-written expressions. SymPy is only
needed for verification, not for simulation.
"""
from __future__ import annotations
import sympy as sp


def derive():
    t = sp.symbols("t")
    l1, m1, m2, c1, c2, I1, I2, g = sp.symbols("l1 m1 m2 c1 c2 I1 I2 g", positive=True)
    q1f, q2f = sp.Function("q1")(t), sp.Function("q2")(t)
    # centres of mass
    x1, y1 = c1 * sp.cos(q1f), c1 * sp.sin(q1f)
    x2 = l1 * sp.cos(q1f) + c2 * sp.cos(q1f + q2f)
    y2 = l1 * sp.sin(q1f) + c2 * sp.sin(q1f + q2f)
    v1sq = sp.diff(x1, t) ** 2 + sp.diff(y1, t) ** 2
    v2sq = sp.diff(x2, t) ** 2 + sp.diff(y2, t) ** 2
    T = (sp.Rational(1, 2) * m1 * v1sq + sp.Rational(1, 2) * I1 * sp.diff(q1f, t) ** 2
         + sp.Rational(1, 2) * m2 * v2sq + sp.Rational(1, 2) * I2 * sp.diff(q1f + q2f, t) ** 2)
    V = m1 * g * y1 + m2 * g * y2
    L = T - V
    qs = [q1f, q2f]
    eqs = []
    for q in qs:
        eqs.append(sp.simplify(sp.diff(sp.diff(L, sp.diff(q, t)), t) - sp.diff(L, q)))
    # Replace functions by plain symbols
    Q1, Q2, V1, V2, A1, A2 = sp.symbols("Q1 Q2 V1 V2 A1 A2")
    rep = {sp.diff(q1f, t, 2): A1, sp.diff(q2f, t, 2): A2,
           sp.diff(q1f, t): V1, sp.diff(q2f, t): V2}
    eqs = [e.subs(rep).subs({q1f: Q1, q2f: Q2}) for e in eqs]
    acc = sp.Matrix([A1, A2])
    E = sp.Matrix(eqs)
    M = sp.simplify(E.jacobian(acc))
    rest = sp.simplify(E - M * acc)  # = C qd + G (no friction here)
    G = sp.simplify(sp.Matrix([sp.diff(V.subs({q1f: Q1, q2f: Q2}), Q1),
                               sp.diff(V.subs({q1f: Q1, q2f: Q2}), Q2)]))
    Cqd = sp.simplify(rest - G)
    syms = dict(l1=l1, m1=m1, m2=m2, c1=c1, c2=c2, I1=I1, I2=I2, g=g,
                Q1=Q1, Q2=Q2, V1=V1, V2=V2)
    Vexpr = V.subs({q1f: Q1, q2f: Q2})
    Texpr = T.subs(rep).subs({q1f: Q1, q2f: Q2})
    return dict(M=M, Cqd=Cqd, G=G, T=Texpr, V=Vexpr, syms=syms)


if __name__ == "__main__":
    r = derive()
    for k in ("M", "Cqd", "G"):
        sp.pprint(r[k])
