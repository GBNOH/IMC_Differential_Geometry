"""1.5 벡터장"""
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg

TITLE = "1.5 · 벡터장"


def build():
    """회전장을 방사장 (x,y,0)으로 바꾸고 원점에서의 값을 확인하세요."""
    s = dg.Scene(TITLE)
    def field(x, y, z):
        return -y, x, 0

    points = [(x, y, 0) for x in range(-2, 3) for y in range(-2, 3)]
    values = s.vector_field(field, points, scale=.3)
    print("위치벡터와 장의 내적", np.sum(points*values, axis=1))

    x, y, z = sp.symbols("x y z", real=True)
    F = sp.Matrix(field(x, y, z))
    dg.explain(s, [("벡터장 F", F), ("편도함수 행렬 · dF", F.jacobian((x, y, z))),
                   ("위치벡터와의 내적", F.dot(sp.Matrix([x, y, z])))], {x: 1, y: 2, z: 0})

    # 직접 해 보기: 회전장을 방사장 (x,y,0)으로 바꾸고 원점에서의 값을 확인하세요.
    return s.fig


if __name__ == "__main__":
    dg.run(build, "1.5")
