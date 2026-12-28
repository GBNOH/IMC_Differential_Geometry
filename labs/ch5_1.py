"""5.1 방향미분"""
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg
from dg import u, v

TITLE = "5.1 · 방향미분"


def build():
    """방향을 (2,1)로 바꾸고 높이의 방향미분과 T의 z성분을 비교하세요."""
    X = (u, v, (u**2-v**2)/2)
    s = dg.symbolic_surface(X, title=TITLE)
    p, d = (.5, .3), (1, 1)
    T = s.tangent_vector(p, d)
    dz = dg.directional_derivative(lambda u, v: s.X(u, v)[2], p, d)
    print("방향미분, z성분", dz, T[2])

    s.steps(p, order=1)

    dz_expr = d[0]*s.xu[2] + d[1]*s.xv[2]
    dg.explain(s, [("방향미분 · a zᵤ + b zᵥ", dz_expr)], dict(zip((u, v), p)))

    # 직접 해 보기: 방향을 (2,1)로 바꾸고 높이의 방향미분과 T의 z성분을 비교하세요.
    return s.fig


if __name__ == "__main__":
    dg.run(build, "5.1")
