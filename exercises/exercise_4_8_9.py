"""연습문제 4.8.9 · 다섯 곡면과 평균곡률"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, BLUE, RED
from modules.figure_plotly import TAU, grid, xyz, run
from modules.exercise_geometry import ellipsoid, enneper

TITLE = "4.8.9  ·  다섯 곡면과 평균곡률"
AXES = (1.6, 1.2, 0.9)
N = 65


def surfaces():
    # 각 곡면과 해석적으로 계산한 평균곡률 H. 타원면은 안쪽 법선 기준.
    u, v = grid(n=N)
    yield "2 · 엔네퍼 곡면", enneper(u, v), np.zeros_like(u)
    x, y = u + v, u - v
    h = (y**2 - x**2) / (2 * (4 + x**2 + y**2)**1.5)
    yield "3 · 안장면", xyz(x, y, u*v), h

    u, v = grid((-1.2, 1.2), (0, TAU), N)
    yield "4 · 현수면", xyz(np.cosh(u)*np.cos(v), np.cosh(u)*np.sin(v), u), np.zeros_like(u)
    u, v = grid((-np.pi / 2, np.pi / 2), (0, TAU), N)
    p, _, h, _ = ellipsoid(v, u, AXES)
    yield "5 · 타원면", p, h

    u, v = grid((-1.35, 1.35), (-1.35, 1.35), N)
    yield "8 · 로그 코사인 곡면", xyz(u, v, np.log(np.cos(u) / np.cos(v))), np.zeros_like(u)


def build_figure():
    d = Activity(TITLE, "안장면은 위쪽, 타원면은 안쪽 법선 기준이다. 파랑은 음수, 흰색은 0, 빨강은 양수다. H가 항상 0인 곡면은?", 1.9)
    for label, points, h in surfaces():
        d.option(label)
        d.patch(points)
        d.option(label + " · H")
        d.surface(points, values=h, colorscale=[[0, BLUE], [0.5, "#f4f5f5"], [1, RED]])
        limit = max(0.05, np.max(np.abs(h)))
        d.fig.data[-1].update(cmin=-limit, cmax=limit, showscale=True,
                              colorbar=dict(title="H", len=0.7), hoverinfo=None,
                              hovertemplate="H = %{surfacecolor:.4f}<extra></extra>")
    return d.build()


if __name__ == "__main__":
    run(build_figure, "4.8.9")
