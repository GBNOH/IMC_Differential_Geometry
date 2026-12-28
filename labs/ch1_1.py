"""1.1 벡터의 연산"""
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg

TITLE = "1.1 · 벡터의 연산"


def build():
    """원점에서 출발하는 b와 b에서 출발하는 a를 그려 평행사변형을 완성하세요."""
    s = dg.Scene(TITLE)
    a = s.vector((1, 0, 1), label="a")
    b = s.vector((0, 2, 0), at=a, label="b", color="royalblue")
    s.vector(a+b, label="a+b", color="seagreen")
    print("합벡터", a+b)

    A, B = sp.Matrix(a), sp.Matrix(b)
    dg.explain(s, [("a", A), ("b", B), ("성분별 덧셈 · a + b", A+B)])

    # 직접 해 보기: 원점에서 출발하는 b와 b에서 출발하는 a를 그려 평행사변형을 완성하세요.
    return s.fig


if __name__ == "__main__":
    dg.run(build, "1.1")
