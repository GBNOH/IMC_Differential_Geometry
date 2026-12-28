"""6.2 곡면 위에서의 적분"""
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg
from dg import u, v

TITLE = "6.2 · 곡면 위에서의 적분"


def build():
    """반지름을 2로 바꾸고 넓이와 전곡률의 변화를 비교하세요."""
    r = 1
    X = tuple(r*c for c in (sp.cos(u)*sp.cos(v), sp.sin(u)*sp.cos(v), sp.sin(v)))
    s = dg.symbolic_surface(X,
                   (0, 2*np.pi), (-np.pi/2, np.pi/2), TITLE)
    s.coordinate_curve((0, 0), "u")
    print("넓이와 전곡률", s.integrate(), s.integrate(s.gaussian_curvature))

    s.steps((0, 0))

    bounds = ((u, *s.ranges[0]), (v, *s.ranges[1]))
    area = sp.sqrt(s.area2)
    total_K = sp.Integral(s.K*area, *bounds)
    dg.explain(s, [("곡면의 넓이 · 수치적분", sp.Integral(area, *bounds)),
                   ("전곡률 · 수치적분", total_K)])

    # 직접 해 보기: 반지름을 2로 바꾸고 넓이와 전곡률의 변화를 비교하세요.
    return s.fig


if __name__ == "__main__":
    dg.run(build, "6.2")
