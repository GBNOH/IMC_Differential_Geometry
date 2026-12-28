"""5.2 공변미분"""
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg
from dg import u, v

TITLE = "5.2 · 공변미분"


def build():
    """p를 적도로 옮기고 두 미분의 차이가 법선에 평행한지 검산하세요."""
    X = (sp.cos(u)*sp.cos(v), sp.sin(u)*sp.cos(v), sp.sin(v))
    s = dg.symbolic_surface(X, (0, 2*np.pi), (-np.pi/2, np.pi/2), TITLE)
    F = sp.Matrix([-sp.sin(u), sp.cos(u), 0])
    field = sp.lambdify((u, v), list(F), "numpy")
    p, d = (.5, .6), (1, 0)
    D = dg.directional_derivative(field, p, d)
    V = s.covariant_derivative(field, p, d)
    s.vector(D, s.point(p), "D")
    s.vector(V, s.point(p), "∇", "royalblue")
    s.tangent_plane(p)
    print("공변미분과 법선의 내적", V @ s.normal(p))

    s.steps(p, order=1)

    D_expr = F.jacobian((u, v))*sp.Matrix(d)
    n = s.area_vector
    tangent = D_expr - n*D_expr.dot(n)/s.area2
    dg.explain(s, [("접벡터장 F", F), ("방향미분 D", D_expr),
                   ("접평면으로 정사영 · D − (D · N)N", tangent.applyfunc(sp.trigsimp))],
               dict(zip((u, v), p)))

    # 직접 해 보기: p를 적도로 옮기고 두 미분의 차이가 법선에 평행한지 검산하세요.
    return s.fig


if __name__ == "__main__":
    dg.run(build, "5.2")
