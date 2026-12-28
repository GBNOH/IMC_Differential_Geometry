"""연습문제 4.5.11 · 포물면의 타원점"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, RED
from modules.figure_plotly import graph, grid, normal_graph, run

TITLE = "4.5.11  ·  포물면의 타원점"
POINTS = [(0, 0), (0.5, 0.25), (-0.8, 0.6), (1, 1)]


def build_figure():
    d = Activity(TITLE, "접점을 바꾸자. 곡면이 접평면을 가로지르는가? K의 부호는 유지되는가?", 1.7)
    limit = max(1, np.max(np.abs(POINTS))) + 0.2
    u, v = grid((-limit, limit), (-limit, limit), n=65)
    d.patch(graph(u, v, 1, 1))
    for a, b in POINTS:
        p = graph(a, b, 1, 1)
        k = 4 / (1 + 4 * (a*a + b*b))**2
        d.option(f"(u, v) = ({a}, {b})    K = {k:.4f}")
        d.plane(p, (1, 0, 2*a), (0, 1, 2*b), size=0.42)
        d.point(p, "p", color=RED)
        d.arrow(p, normal_graph(a, b, 1, 1), color=RED)
    return d.build()


if __name__ == "__main__":
    run(build_figure, "4.5.11")
