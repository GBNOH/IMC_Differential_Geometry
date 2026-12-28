"""연습문제 5.5.2 · 타원윤환면의 가우스곡률"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, BLUE, RED
from modules.figure_plotly import TAU, grid, xyz, run

TITLE = "5.5.2  ·  타원윤환면의 가우스곡률"
R = 2
AXES = [(0.7, 0.7), (1.2, 0.55), (0.55, 1.2)]


def build_figure():
    d = Activity(TITLE, "y축 둘레로 타원을 회전한다. 안팎의 K 부호와 K=0인 두 원을 비교하자.", 3)
    u, v = grid((0, TAU), (0, TAU), 65)
    for a, b in AXES:
        if not R > a > 0 or b <= 0:
            raise ValueError("타원윤환면은 R > a > 0, b > 0이어야 합니다.")
        radius = R + a*np.cos(u)
        k = a*b*b*np.cos(u)/(radius*(a*a*np.sin(u)**2+b*b*np.cos(u)**2)**2)
        d.option(f"a={a} · b={b} · R={R}")
        d.surface(xyz(radius*np.cos(v), b*np.sin(u), radius*np.sin(v)), values=k,
                  colorscale=[[0, BLUE], [0.5, "#f5f5f5"], [1, RED]])
        d.fig.data[-1].update(showscale=True, colorbar=dict(title="K", len=0.7),
                              hoverinfo=None, hovertemplate="K=%{surfacecolor:.3f}<extra></extra>")
        for h in (-b, b):
            d.curve(xyz(R*np.cos(v[0]), h, R*np.sin(v[0])), width=5)
    return d.build()


if __name__ == "__main__":
    run(build_figure, "5.5.2")
