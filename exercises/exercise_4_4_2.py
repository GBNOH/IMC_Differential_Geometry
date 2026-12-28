"""연습문제 4.4.2 · 측면곡선과 회전축"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, RED
from modules.figure_plotly import TAU, grid, torus, xyz, run

TITLE = "4.4.2  ·  측면곡선과 회전축"
ANGLES = (45, 180, 360)


def build_figure():
    d = Activity(TITLE, "빨간 생성곡선을 지정한 축 둘레로 돌리자. 반지름은 어떤 좌표가 결정하는가?", 2.5)
    for letter, axis in [("a", "x"), ("b", "z"), ("c", "x")]:
        for angle in ANGLES:
            d.option(f"({letter}) {axis}축 · {angle}°")
            u, v = grid((0, TAU) if letter == "b" else (-1.3, 1.3), (0, np.deg2rad(angle)), 49)
            if letter == "a":
                p = xyz(u, np.cosh(u)*np.cos(v), np.cosh(u)*np.sin(v))
            elif letter == "b":
                p = torus(v, u, R=2, r=1)
            else:
                p = xyz(u, -(1+u*u)*np.sin(v), (1+u*u)*np.cos(v))
            d.patch(p)
            d.curve(p[:, 0], color=RED, width=7)
    return d.build(active=len(ANGLES)-1)


if __name__ == "__main__":
    run(build_figure, "4.4.2")
