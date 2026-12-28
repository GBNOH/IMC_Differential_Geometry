"""2.4 임의속력곡선"""
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg
from dg import t

TITLE = "2.4 · 임의속력곡선"


def build():
    """각도를 t로 바꾸고 속력과 곡률 중 무엇이 달라지는지 확인하세요."""
    X = (2*sp.cos(t**2), 2*sp.sin(t**2))
    s = dg.symbolic_curve(X, (.2, 2.4), TITLE)
    for at in (.5, 1., 2.):
        s.tangent_vector(at)
        print("t, 속력, 곡률", at, s.speed(at), s.curvature(at))
    print("호장", s.length())

    s.steps(1)

    V = s.jet[0]
    speed = sp.sqrt(sp.trigsimp(V.dot(V)))
    dg.explain(s, [("호장 · 속력의 수치적분", sp.Integral(speed, (t, *s.interval)))])

    # 직접 해 보기: 각도를 t로 바꾸고 속력과 곡률 중 무엇이 달라지는지 확인하세요.
    return s.fig


if __name__ == "__main__":
    dg.run(build, "2.4")
