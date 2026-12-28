"""5.3 모양연산자"""
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg
from dg import u, v

TITLE = "5.3 · 모양연산자"


def build():
    """다른 방향에서 -dN과 모양연산자의 결과가 같은지 확인하세요."""
    X = (u, v, (u**2-v**2)/2)
    s = dg.symbolic_surface(X, title=TITLE)
    p, d = (.3, .1), (1, 0)
    A = s.shape_operator(p)
    W = s.tangent_vector(p, A @ d, label="S(T)")
    dN = dg.directional_derivative(lambda u, v: s.normal((u, v)), p, d)
    print("모양연산자", A)
    print("S(T) = -dN(T)", np.allclose(W, -dN, atol=1e-5))

    s.steps(p)

    I, II = s.forms
    A_expr = (I.inv()*II).applyfunc(sp.simplify)
    dg.explain(s, [("모양연산자 · I⁻¹ II", A_expr),
                   ("좌표 성분 · A d", A_expr*sp.Matrix(d))], dict(zip((u, v), p)))

    # 직접 해 보기: 다른 방향에서 -dN과 모양연산자의 결과가 같은지 확인하세요.
    return s.fig


if __name__ == "__main__":
    dg.run(build, "5.3")
