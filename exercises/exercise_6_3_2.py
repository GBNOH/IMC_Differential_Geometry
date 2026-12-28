"""연습문제 6.3.2 · 안장면 위의 측지선"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, BLUE
from modules.figure_plotly import ACCENT, grid, unit, xyz, run

TITLE = "6.3.2  ·  안장면 위의 측지선"
TIMES = (-1, -0.5, 0, 0.5, 1)


def acceleration(t):
    v = np.array([1, -1, -2*t])
    a = np.array([0, 0, -2])
    return a, (a - v*(a@v)/(v@v))/(v@v)


def build_figure():
    d = Activity(TITLE, "빨강은 시간 가속도, 파랑은 호장 가속도다. 어느 쪽이 항상 접평면에 수직인가?", 1.5)
    limit = max(1, np.max(np.abs(TIMES))) + 0.2
    x, y = grid((-limit, limit), (-limit, limit), 41)
    d.surface(xyz(x, y, x*y), opacity=0.5)
    s = np.linspace(-limit, limit, 201)
    d.curve(xyz(s, -s, -s*s), color=ACCENT, width=6)
    for t in TIMES:
        p = np.array([t, -t, -t*t])
        n = unit([t, -t, 1])
        a, b = acceleration(t)
        kg = np.linalg.norm(b-(b@n)*n)
        d.option(f"t={t} · 측지곡률 {kg:.4f} · 방향 비교용 길이 빨강 1, 파랑 0.8")
        d.plane(p, [1, 0, -t], [0, 1, t], size=0.45)
        d.vector(p, unit(a))
        d.vector(p, 0.8*unit(b), color=BLUE)
        d.point(p, "p")
    return d.build()


if __name__ == "__main__":
    run(build_figure, "6.3.2")
