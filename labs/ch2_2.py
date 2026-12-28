"""2.2 곡률과 열률"""
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg
from dg import t

TITLE = "2.2 · 곡률과 열률"


def build():
    """높이 증가율 b의 부호를 바꾸고 열률과 밀착원의 반지름을 비교하세요."""
    b = sp.Rational(1, 2)
    X = (sp.cos(t), sp.sin(t), b*t)
    s = dg.symbolic_curve(X, (-4, 4), TITLE)
    s.frenet_frame(0)
    center, radius = s.osculating_circle(0)
    print("곡률, 열률, 반지름", s.curvature(0), s.torsion(0), radius)

    s.steps(0)

    # 직접 해 보기: 높이 증가율 b의 부호를 바꾸고 열률과 밀착원의 반지름을 비교하세요.
    return s.fig


if __name__ == "__main__":
    dg.run(build, "2.2")
