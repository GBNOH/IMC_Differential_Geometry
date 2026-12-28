"""연습문제 4.3.4 · 안장면과 접평면의 교선"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, BLUE, RED
from modules.figure_plotly import grid, xyz, run

TITLE = "4.3.4  ·  안장면과 접평면의 교선"
POINTS = [(1, 2), (0.5, 0.5), (0, 0)]


def build_figure():
    d = Activity(TITLE, "z=xy와 접평면의 높이 차는 (x−a)(y−b)이다. 어느 두 직선에서 0이 되는가?", 2)
    xs, ys = np.asarray(POINTS).T
    x, y = grid((xs.min()-0.8, xs.max()+0.6), (ys.min()-0.6, ys.max()+0.4), 41)
    d.surface(xyz(x, y, x*y), opacity=0.6)
    for a, b in POINTS:
        d.option(f"p=({a}, {b}, {a*b}) · x={a} 또는 y={b}")
        d.surface(xyz(x, y, b*x+a*y-a*b), color="#f3c580", opacity=0.45)
        d.curve(xyz(a, y[0], a*y[0]), color=RED, width=7)
        d.curve(xyz(x[:, 0], b, b*x[:, 0]), color=BLUE, width=7)
        d.point([a, b, a*b], "p")
    return d.build()


if __name__ == "__main__":
    run(build_figure, "4.3.4")
