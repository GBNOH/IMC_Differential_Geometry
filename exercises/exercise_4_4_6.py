"""연습문제 4.4.6 · 일엽쌍곡면의 두 모선군"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, BLUE, RED
from modules.figure_plotly import TAU, grid, xyz, run

TITLE = "4.4.6  ·  일엽쌍곡면의 두 모선군"
POINTS = [(1, 0, 0), (2, 1, 2)]
COUNT = 16


def ruling(u, z, sign):
    return xyz(np.cos(u) - sign*z*np.sin(u), np.sin(u) + sign*z*np.cos(u), z)


def through(point, z, sign):
    x, y, h = point
    if not np.isclose(x*x + y*y - h*h, 1):
        raise ValueError(f"{point}는 일엽쌍곡면 x²+y²−z²=1 위의 점이어야 합니다.")
    u = np.arctan2(y - sign*h*x, x + sign*h*y)
    return ruling(u, z, sign)


def build_figure():
    d = Activity(TITLE, "x² + y² − z² = 1  ·  두 점을 각각 지나는 모선을 찾고 방향벡터를 비교하자.", 2.8)
    extent = max(abs(p[2]) for p in POINTS) + 0.3
    t, z = grid((0, TAU), (-extent, extent))
    d.surface(ruling(t, z, 1), opacity=0.32)
    for p in POINTS:
        d.point(p, str(p))
    heights = np.array([-extent, extent])
    for label, signs in [("+π/4", [1]), ("−π/4", [-1]), ("두 모선군", [1, -1])]:
        d.option(label)
        for sign in signs:
            color = RED if sign == 1 else BLUE
            for u in np.linspace(0, TAU, COUNT, endpoint=False):
                d.curve(ruling(u, heights, sign), color=color, width=2)
            for p in POINTS:
                line = through(p, heights, sign)
                direction = (line[1] - line[0]) / np.ptp(heights)
                d.curve(line, width=7, color=color, name=f"{p} + t {direction.round(3)}")
    return d.build(active=2)


if __name__ == "__main__":
    run(build_figure, "4.4.6")
