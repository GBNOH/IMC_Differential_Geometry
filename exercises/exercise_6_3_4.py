"""연습문제 6.3.4 · 경선과 측지 위선"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, BLUE, RED
from modules.figure_plotly import TAU, grid, torus, run

TITLE = "6.3.4  ·  경선과 측지 위선"
R, r = 1.5, 0.6


def build_figure():
    if not R > r > 0:
        raise ValueError("윤환면의 반지름은 R > r > 0이어야 합니다.")
    d = Activity(TITLE, "경선과 여러 위선을 비교하자. 경선 접선이 회전축과 평행한 지점에서 위선의 측지곡률은?", 2.2)
    u, v = grid((0, TAU), (0, TAU), 49)
    d.surface(torus(u, v, R, r), opacity=0.45)
    t = np.linspace(0, TAU, 241)
    d.curve(torus(0, t, R, r), color=BLUE, width=6)
    for a in np.arange(0, 360, 45):
        b = np.deg2rad(a)
        kg = abs(np.sin(b))/(R+r*np.cos(b))
        d.option(f"단면각 {a}° · 경선 κg=0 · 위선 |κg|={kg:.3f}")
        d.curve(torus(t, b, R, r), color=RED, width=6)
        d.vector(torus(0, b, R, r), [-0.8*np.sin(b), 0, 0.8*np.cos(b)], color=BLUE)
    return d.build()


if __name__ == "__main__":
    run(build_figure, "6.3.4")
