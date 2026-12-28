"""1.4 직선과 평면"""
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg

TITLE = "1.4 · 직선과 평면"


def build():
    """직선 방향을 (1,0,0)으로 바꾸고 교점이 있는지 판정하세요."""
    s = dg.Scene(TITLE)
    n = s.plane((0, 0, 0), (1, 0, 0), (0, 1, 0))
    p = np.array([0, 0, 1])
    d = np.array([.5, 0, -1])
    s.line(p, d, (0, 2))
    if not np.isclose(n @ d, 0):
        q = p - (n @ p)/(n @ d)*d
        s.drawing.point(q, "Q")
        print("교점", q)

    line = sp.Matrix(p) + dg.t*sp.Matrix(d)
    dg.explain(s, [("직선 · p + td", line), ("평면의 법선", sp.Matrix(n)),
                   ("교점 조건 · n · (p + td) = 0", sp.Eq(line.dot(sp.Matrix(n)), 0, evaluate=False))])

    # 직접 해 보기: 직선 방향을 (1,0,0)으로 바꾸고 교점이 있는지 판정하세요.
    return s.fig


if __name__ == "__main__":
    dg.run(build, "1.4")
