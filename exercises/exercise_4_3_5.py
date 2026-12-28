"""연습문제 4.3.5 · 등위면의 특이점"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, RED
from modules.figure_plotly import TAU, grid, xyz, run

TITLE = "4.3.5  ·  등위면의 특이점"
VALUES = (-2, -1.2, -1, -0.8, 0, 1)


def sheets(c):
    # x=p+q, y=p−q이면 p²+(z−1)² = q²+c+1.
    t, s = grid((0, TAU), (0, 1.5), 65)
    for sign in (-1, 1):
        if c < -1:
            radius = s
            q = sign * np.sqrt(s**2 - (c + 1))
        else:
            q = sign * s
            radius = np.sqrt(s**2 + (c + 1))
        p = radius * np.cos(t)
        yield xyz(p + q, p - q, 1 + radius * np.sin(t))


def build_figure():
    d = Activity(TITLE, "xy + z(z−2) = c  ·  c가 −1을 통과할 때 두 조각은 어떻게 연결되는가?", 2.5)
    for c in VALUES:
        d.option(f"c = {c}")
        for points in sheets(c):
            d.patch(points)
        if c == -1:
            d.point([0, 0, 1], "(0, 0, 1)", color=RED)
    return d.build(active=VALUES.index(-1) if -1 in VALUES else 0)


if __name__ == "__main__":
    run(build_figure, "4.3.5")
