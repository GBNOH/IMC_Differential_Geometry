"""연습문제 1.3.8 · 혼합곱과 유향 부피"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, BLUE, RED
from modules.figure_plotly import ACCENT, run

TITLE = "1.3.8  ·  혼합곱과 유향 부피"
A = np.array([1.5, 0, 0])
B = np.array([0.5, 1.5, 0])


def build_figure():
    d = Activity(TITLE, "빨간 벡터를 밑면 너머로 옮기자. 순환 치환과 두 벡터의 교환은 어떻게 다른가?")
    for h in (1.5, 0.5, 0, -0.5, -1.5):
        c = np.array([-0.4, 0.3, h])
        v = np.cross(A, B) @ c
        d.option(f"h={h} · (a×b)·c={v:g} · (b×c)·a={np.cross(B,c)@A:g} · a·(b×c)={A@np.cross(B,c):g}")
        d.text([-1.1, 0.3, 1.65], f"(b×a)·c={np.cross(B,A)@c:g}")
        d.plane((A+B)/2, A/2, B/2, size=1)
        for x, y, z in [(A, B, c), (B, c, A), (c, A, B)]:
            for p in (y, z, y+z):
                d.curve([p, p+x], width=2)
        for x, label, color in [(A, "a", BLUE), (B, "b", ACCENT), (c, "c", RED)]:
            d.vector(np.zeros(3), x, label, color)
    return d.build()


if __name__ == "__main__":
    run(build_figure, "1.3.8")
