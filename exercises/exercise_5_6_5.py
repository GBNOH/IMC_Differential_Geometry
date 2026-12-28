"""연습문제 5.6.5 · 쐐기곱과 유향 넓이"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import BLUE, Flat, RED
from modules.figure_plotly import run

TITLE = "5.6.5  ·  쐐기곱과 유향 넓이"
MATRIX = np.array([[2, 1], [-0.5, 1]])


def build_figure():
    d = Flat(TITLE, "점선 단위정사각형을 선형사상으로 옮기자. f와 g를 바꾸면 넓이와 방향은?", (-2, 4), (-2, 4))
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]])
    d.line(square, dash="dot")
    for label, m in [("df∧dg", MATRIX), ("dg∧df", MATRIX[::-1]), ("df∧df", MATRIX[[0, 0]])]:
        det = np.linalg.det(m)
        d.option(f"{label} · det={det:g} · 넓이 {abs(det):g}")
        d.line(square @ m.T)
        d.fig.data[-1].fill = "toself"
        d.vector([0, 0], m[:, 0], RED)
        d.vector([0, 0], m[:, 1], BLUE)
    return d.build()


if __name__ == "__main__":
    run(build_figure, "5.6.5")
