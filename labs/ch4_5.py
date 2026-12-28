"""4.5 기본형식"""
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg
from dg import u, v

TITLE = "4.5 · 기본형식"


def build():
    """방향 d를 바꿔 제1기본형식으로 구한 길이의 제곱을 검산하세요."""
    X = (u, v, (u**2-v**2)/2)
    s = dg.symbolic_surface(X, title=TITLE)
    p, d = (.5, .4), np.array([1, 1])
    I, II = s.fundamental_forms(p)
    T = s.tangent_vector(p, d)
    s.tangent_plane(p)
    print("제1, 제2기본형식", I, II)
    print("두 계산", d @ I @ d, T @ T)

    s.steps(p)

    I, II = s.forms
    D = sp.Matrix(d)
    dg.explain(s, [("길이의 제곱 · dᵀ I d", D.dot(I*D))], dict(zip((u, v), p)))

    # 직접 해 보기: 방향 d를 바꿔 제1기본형식으로 구한 길이의 제곱을 검산하세요.
    return s.fig


if __name__ == "__main__":
    dg.run(build, "4.5")
