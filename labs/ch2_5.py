"""2.5 곡률과 열률의 관계"""
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg
from dg import t

TITLE = "2.5 · 곡률과 열률의 관계"


def build():
    """z를 t²로 바꿔 τ/κ와 축의 방향이 여전히 일정한지 조사하세요."""
    X = (2*sp.cos(t), 2*sp.sin(t), t)
    s = dg.symbolic_curve(X, (-4, 4), TITLE)
    for at in (-3, 0, 3):
        T, N, B, k, tau = s.frame(at)
        axis = dg.unit(tau*T + k*B)
        s.vector(axis, s.point(at))
        print("열률/곡률, 축", tau/k, axis)

    s.steps(0)

    # 직접 해 보기: z를 t²로 바꿔 τ/κ와 축의 방향이 여전히 일정한지 조사하세요.
    return s.fig


if __name__ == "__main__":
    dg.run(build, "2.5")
