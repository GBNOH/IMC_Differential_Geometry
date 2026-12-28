"""6.4 가우스–보네 정리"""
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg
from dg import u, v

TITLE = "6.4 · 가우스–보네 정리"


def build():
    """구면으로 바꾸고 적분 범위를 조정해 오일러 지표를 다시 구하세요."""
    r = sp.Rational(13, 20)
    X = ((2+r*sp.cos(v))*sp.cos(u), (2+r*sp.cos(v))*sp.sin(u), r*sp.sin(v))
    s = dg.symbolic_surface(X, (0, 2*np.pi), (0, 2*np.pi), TITLE)
    s.coordinate_curve((0, 0), "u")
    s.coordinate_curve((0, 0), "v", "royalblue")
    total = s.integrate(s.gaussian_curvature)
    print("전곡률, 추정 오일러 지표", total, total/(2*np.pi))

    s.steps((0, 0))

    bounds = ((u, *s.ranges[0]), (v, *s.ranges[1]))
    area = sp.sqrt(s.area2)
    total_K = sp.Integral(s.K*area, *bounds)
    dg.explain(s, [("곡면의 넓이 · 수치적분", sp.Integral(area, *bounds)),
                   ("전곡률 · 수치적분", total_K),
                   ("닫힌 곡면의 오일러 지표 · ∫K dA / 2π", total_K/(2*sp.pi))])

    # 직접 해 보기: 구면으로 바꾸고 적분 범위를 조정해 오일러 지표를 다시 구하세요.
    return s.fig


if __name__ == "__main__":
    dg.run(build, "6.4")
