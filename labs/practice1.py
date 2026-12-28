"""1장 독립 과제 · 벡터가 만드는 평행사변형"""
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg


def build():
    """np.cross로 a×b를 계산하고 s.vector로 그리세요. np.linalg.norm으로 넓이를 구하세요. 예상값은 √3입니다. a와 b를 교환한 그림도 비교하세요."""
    s = dg.Scene("1장 · 외적과 넓이")
    a = s.vector((1, 1, 0), label="a")
    b = s.vector((0, 1, 1), label="b", color="royalblue")

    dg.explain(s, [("벡터 a", sp.Matrix(a)), ("벡터 b", sp.Matrix(b))])

    # TODO 1. np.cross로 a×b를 계산하고 s.vector로 그리세요.
    # TODO 2. np.linalg.norm으로 넓이를 구하세요. 예상값은 √3입니다.
    # TODO 3. a와 b를 교환한 그림도 비교하세요.

    return s.fig


if __name__ == "__main__":
    dg.run(build, "실습 1")
