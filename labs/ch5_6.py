"""5.6 미분형식"""
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg

TITLE = "5.6 · 미분형식"


def build():
    """두 1차 형식의 순서를 바꾸고 쐐기곱의 부호를 예측하세요."""
    s = dg.Scene(TITLE)
    a, b = (1, .5), (-.5, 1)
    s.plane((0, 0, 0), (*a, 0), (*b, 0))
    s.vector((*a, 0), label="a")
    s.vector((*b, 0), label="b", color="royalblue")
    # α = -v du + u dv
    def alpha(u, v):
        return -v, u

    print("a∧b의 계수", dg.wedge(a, b))
    print("dα의 계수", dg.exterior_derivative(alpha, (0, 0)))

    P, Q = alpha(dg.u, dg.v)
    dg.explain(s, [("α의 계수 (P,Q)", sp.Matrix([P, Q])), ("∂Q/∂u", Q.diff(dg.u)),
                   ("∂P/∂v", P.diff(dg.v)), ("dα의 계수", Q.diff(dg.u)-P.diff(dg.v)),
                   ("쐐기곱 · 행렬식", sp.Matrix([a, b]).det())])

    # 직접 해 보기: 두 1차 형식의 순서를 바꾸고 쐐기곱의 부호를 예측하세요.
    return s.fig


if __name__ == "__main__":
    dg.run(build, "5.6")
