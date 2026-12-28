"""3.2 폐공간곡선의 전곡률"""
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg
from dg import t

TITLE = "3.2 · 폐공간곡선의 전곡률"


def build():
    """a를 0으로 놓고 펜헬 정리의 등호가 성립하는지 확인하세요."""
    a = sp.Rational(2, 5)
    X = (sp.cos(t), sp.sin(t), a*sp.sin(3*t))
    s = dg.symbolic_curve(X, (0, 2*np.pi), TITLE)
    s.tangent_vector(0)
    print("전곡률 / 2π", s.total_curvature()/(2*np.pi))

    s.steps(0)

    V, A, _ = s.jet
    density = V.cross(A).norm()/V.dot(V)
    dg.explain(s, [("전곡률 · κ ds의 수치적분", sp.Integral(density, (t, *s.interval)))])

    # 직접 해 보기: a를 0으로 놓고 펜헬 정리의 등호가 성립하는지 확인하세요.
    return s.fig


if __name__ == "__main__":
    dg.run(build, "3.2")
