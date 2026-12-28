"""연습문제 4.5.2 · 쌍곡포물면의 접평면과 법선"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, BLUE
from modules.figure_plotly import graph, grid, normal_graph, run

TITLE = "4.5.2  ·  쌍곡포물면의 접평면과 법선"
POINTS = [(1, 1), (0, 0), (-1, 1), (1, 0)]


def build_figure():
    d = Activity(TITLE, "두 좌표 접벡터와 빨간 법선의 내적을 확인하자. 접평면은 어디에서 수평인가?", 2)
    limit = max(1, np.max(np.abs(POINTS))) + 0.4
    x, y = grid((-limit, limit), (-limit, limit), 49)
    d.patch(graph(x, y, 1, -1))
    for a, b in POINTS:
        p = graph(a, b, 1, -1)
        e, f = np.array([1, 0, 2*a]), np.array([0, 1, -2*b])
        n = normal_graph(a, b, 1, -1)
        d.option(f"({a}, {b}) · 법선 방향 {np.cross(e,f)} · 접평면 z={2*a:g}x{-2*b:+g}y{b*b-a*a:+g}")
        d.plane(p, e, f, size=0.48)
        d.vector(p, n, "N")
        for w in (e, f):
            d.vector(p, 0.45*w, color=BLUE)
        d.point(p, "p")
    return d.build()


if __name__ == "__main__":
    run(build_figure, "4.5.2")
