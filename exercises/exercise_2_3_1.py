"""연습문제 2.3.1 · 곡률에서 평면곡선 복원"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import BLUE, Flat, RED
from modules.figure_plotly import run

TITLE = "2.3.1  ·  곡률에서 평면곡선 복원"
LIMIT = 3


def build_figure():
    if LIMIT <= 0:
        raise ValueError("LIMIT는 양수여야 합니다.")
    extent = max(1.3, 1.15*np.hypot(np.arcsinh(LIMIT), np.hypot(1, LIMIT)-1))
    d = Flat(TITLE, "κ를 적분한 접선각으로 경로를 복원하자. 초기각이 바뀌어도 곡률은 같은가?", (-extent, extent), (-extent, extent))
    s = np.linspace(-LIMIT, LIMIT, 801)
    d.chart(s, 1/(1+s*s), "κ(s)", xlabel="s")
    for angle in (0, 30, 90, 180):
        theta = np.arctan(s) + np.deg2rad(angle)
        tangent = np.column_stack((np.cos(theta), np.sin(theta)))
        steps = (tangent[1:] + tangent[:-1]) * (s[1] - s[0])/2
        p = np.vstack(([0, 0], steps.cumsum(axis=0)))
        p -= p[len(s)//2]
        d.option(f"초기각 {angle}°")
        d.line(p)
        d.vector([0, 0], tangent[len(s)//2], RED)
        d.chart(s, theta, "접선각", BLUE, xlabel="s")
    return d.build()


if __name__ == "__main__":
    run(build_figure, "2.3.1")
