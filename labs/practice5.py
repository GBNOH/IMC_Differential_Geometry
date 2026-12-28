"""5장 독립 과제 · 구면의 모양연산자"""
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg
from dg import u, v


def build():
    """s.shape_operator로 행렬 A를 구하세요. 바깥 법선에서 A는 -단위행렬입니다. s.tangent_vector로 d와 A @ d에 해당하는 벡터를 서로 다른 색으로 그리세요. s.normal_vector로 법선을 추가하고 p를 바꾸어 실험하세요."""
    X = (sp.cos(u)*sp.cos(v), sp.sin(u)*sp.cos(v), sp.sin(v))
    s = dg.symbolic_surface(X, (0, 2*np.pi), (-np.pi/2, np.pi/2), "5장 · 구면")
    p = (1, .4)
    d = np.array([1, 0])

    s.steps(p, order=1)

    # TODO 1. s.shape_operator로 행렬 A를 구하세요. 바깥 법선에서 A는 -단위행렬입니다.
    # TODO 2. s.tangent_vector로 d와 A @ d에 해당하는 벡터를 서로 다른 색으로 그리세요.
    # TODO 3. s.normal_vector로 법선을 추가하고 p를 바꾸어 실험하세요.

    return s.fig


if __name__ == "__main__":
    dg.run(build, "실습 5")
