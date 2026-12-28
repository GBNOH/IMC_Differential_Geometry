"""1.2 내적과 정사영"""
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sympy as sp

import dg

TITLE = "1.2 · 내적과 정사영"


def build():
    """v를 a와 수직으로 바꿔 정사영의 길이를 확인하세요."""
    s = dg.Scene(TITLE)
    a = s.vector((2, 0, 0), label="a")
    v = s.vector((1, 2, 1), label="v", color="royalblue")
    p = dg.projection(v, a)
    s.vector(p, label="p", color="seagreen")
    s.vector(v-p, at=p, color="gray")
    print("내적과 수직 성분의 검산", a @ v, a @ (v-p))

    A, V = sp.Matrix(a), sp.Matrix(v)
    dg.explain(s, [("a", A), ("v", V), ("내적 · a · v", A.dot(V)),
                   ("정사영 계수 · (a · v)/(a · a)", A.dot(V)/A.dot(A)),
                   ("정사영", A.dot(V)*A/A.dot(A))])

    # 직접 해 보기: v를 a와 수직으로 바꿔 정사영의 길이를 확인하세요.
    return s.fig


if __name__ == "__main__":
    dg.run(build, "1.2")
