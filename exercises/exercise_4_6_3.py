"""연습문제 4.6.3 · 원점에서의 법단면"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, RED
from modules.figure_plotly import graph, grid, run

TITLE = "4.6.3  ·  원점에서의 법단면"
ANGLES = range(0, 180, 15)


def build_figure():
    d = Activity(TITLE, "빨간 법단면을 돌려 보자. 원점의 곡률은 방향에 따라 달라지는가?", 1.4)
    x, y = grid(n=41)
    d.surface(graph(x, y, 1, 1), opacity=0.5)
    t = np.linspace(-1, 1, 101)
    angles = np.linspace(0, 180, 181)
    d.chart(angles, 2*np.ones_like(angles), "법곡률", xlabel="방향각 (°)")
    for a in ANGLES:
        v = np.array([np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a)), 0])
        d.option(f"θ={a}° · κₙ={2*(v@v):.2f}")
        d.plane([0, 0, 0.5], v, [0, 0, 0.6], size=1.1)
        d.curve(graph(v[0]*t, v[1]*t, 1, 1), color=RED, width=7)
        d.chart([a], [2], "단면", RED, True, "방향각 (°)")
    return d.build()


if __name__ == "__main__":
    run(build_figure, "4.6.3")
