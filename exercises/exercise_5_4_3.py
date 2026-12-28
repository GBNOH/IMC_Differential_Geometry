"""연습문제 5.4.3 · 안장면의 점근선"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, BLUE, RED
from modules.figure_plotly import grid, xyz, run

TITLE = "5.4.3  ·  안장면의 점근선"
POINTS = [(0, 0), (0.4, 0.3), (-0.5, 0.5)]


def build_figure():
    d = Activity(TITLE, "z=xy에서 두 직선과 검은 곡선을 비교하자. 법곡률이 0인 방향은?", 1.4)
    limit = max(1, np.max(np.abs(POINTS)) + 0.5)
    u, v = grid((-limit, limit), (-limit, limit), n=41)
    d.surface(xyz(u, v, u*v), opacity=0.5)
    t = np.linspace(-limit, limit, 101)
    for a, b in POINTS:
        d.option(f"x={a}, y={b} · 두 점근방향")
        d.curve(xyz(a, t, a*t), color=BLUE, width=6)
        d.curve(xyz(t, b, t*b), color=RED, width=6)
        s = t*0.5/limit
        d.curve(xyz(a+s, b+s, (a+s)*(b+s)), width=5)
        d.point([a, b, a*b], "p")
        theta = np.linspace(0, np.pi, 181)
        kn = np.sin(2*theta)/np.sqrt(1+a*a+b*b)/(1+(b*np.cos(theta)+a*np.sin(theta))**2)
        d.chart(np.degrees(theta), kn, "법곡률", xlabel="매개평면 방향각 (°)")
    return d.build()


if __name__ == "__main__":
    run(build_figure, "5.4.3")
