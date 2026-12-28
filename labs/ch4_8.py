"""4.8 가우스곡률과 평균곡률"""
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg
from dg import u, v

TITLE = "4.8 · 가우스곡률과 평균곡률"


def build():
    """윤환면의 안쪽과 바깥쪽에서 K의 부호가 다른 이유를 설명하세요."""
    r = sp.Rational(13, 20)
    X = ((2+r*sp.cos(v))*sp.cos(u), (2+r*sp.cos(v))*sp.sin(u), r*sp.sin(v))
    s = dg.symbolic_surface(X, (0, 2*np.pi), (0, 2*np.pi), TITLE)
    for angle in (0, np.pi/2, np.pi):
        p = (0, angle)
        K, H = s.gaussian_curvature(p), s.mean_curvature(p)
        s.normal_vector(p, label=f"K={K:.2f}")
        print("v, K, H", angle, K, H)

    s.steps((0, sp.pi))

    # 직접 해 보기: 윤환면의 안쪽과 바깥쪽에서 K의 부호가 다른 이유를 설명하세요.
    return s.fig


if __name__ == "__main__":
    dg.run(build, "4.8")
