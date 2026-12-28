"""4.4 매개변수표현"""
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg
from dg import u, v

TITLE = "4.4 · 매개변수표현"


def build():
    """X(v,u)로 순서를 뒤집고 원점의 법선 방향을 비교하세요."""
    X = (u+v, u-v, u*v)
    s = dg.symbolic_surface(X, title=TITLE)
    for t in np.linspace(-1, 1, 7):
        s.coordinate_curve((t, t), "u")
        s.coordinate_curve((t, t), "v", "royalblue")
    print("단위법선", s.normal_vector((0, 0)))

    s.steps((0, 0), order=1)

    # 직접 해 보기: X(v,u)로 순서를 뒤집고 원점의 법선 방향을 비교하세요.
    return s.fig


if __name__ == "__main__":
    dg.run(build, "4.4")
