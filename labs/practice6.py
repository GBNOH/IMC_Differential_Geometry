"""6장 독립 과제 · 닫힌 곡면의 오일러 지표"""
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg
from dg import u, v


def build():
    """s.integrate에 s.gaussian_curvature를 함수로 넘겨 전곡률을 구하세요. 결과를 2π로 나누어 오일러 지표를 추정하세요. 구면의 식과 위도 범위 (-π/2, π/2)로 교체하여 0과 2를 비교하세요."""
    r = sp.Rational(13, 20)
    X = ((2+r*sp.cos(v))*sp.cos(u), (2+r*sp.cos(v))*sp.sin(u), r*sp.sin(v))
    s = dg.symbolic_surface(X, (0, 2*np.pi), (0, 2*np.pi), "6장 · 전곡률")

    s.steps((0, 0), order=1)

    # TODO 1. s.integrate에 s.gaussian_curvature를 함수로 넘겨 전곡률을 구하세요.
    # TODO 2. 결과를 2π로 나누어 오일러 지표를 추정하세요.
    # TODO 3. 구면의 식과 위도 범위 (-π/2, π/2)로 교체하여 0과 2를 비교하세요.

    return s.fig


if __name__ == "__main__":
    dg.run(build, "실습 6")
