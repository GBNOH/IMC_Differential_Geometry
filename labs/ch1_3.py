"""1.3 외적"""
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg

TITLE = "1.3 · 외적"


def build():
    """a와 b의 순서를 뒤집고 넓이와 법선 방향을 비교하세요."""
    s = dg.Scene(TITLE)
    a = s.vector((1, 0, 0), label="a")
    b = s.vector((.5, 1, 0), label="b", color="royalblue")
    n = s.vector(np.cross(a, b), label="a×b", color="seagreen")
    print("평행사변형 넓이", np.linalg.norm(n))

    A, B = sp.Matrix(a), sp.Matrix(b)
    dg.explain(s, [("a", A), ("b", B), ("외적 · a × b", A.cross(B)),
                   ("넓이 · ‖a × b‖", A.cross(B).norm())])

    # 직접 해 보기: a와 b의 순서를 뒤집고 넓이와 법선 방향을 비교하세요.
    return s.fig


if __name__ == "__main__":
    dg.run(build, "1.3")
