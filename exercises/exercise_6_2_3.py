"""연습문제 6.2.3 · 타원면의 전곡률"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, RED
from modules.figure_plotly import TAU, grid, run
from modules.exercise_geometry import ellipsoid

TITLE = "6.2.3  ·  타원면의 전곡률"
AXES = [(1, 1, 1), (1.7, 1, 0.8), (2, 1.2, 0.6)]
STEPS = [8, 16, 32, 64, 128]


def total(axes, n):
    step = np.pi/n
    lon, lat = np.meshgrid((np.arange(2*n)+0.5)*step, (np.arange(n)+0.5)*step-np.pi/2)
    _, k, _, da = ellipsoid(lon, lat, axes)
    return np.sum(k*da)*step**2


def build_figure():
    d = Activity(TITLE, "반축을 바꾸면 K의 분포가 달라진다. 면적요소를 곱해 합한 값은 어디로 수렴하는가?", 2)
    u, v = grid((0, TAU), (-np.pi/2, np.pi/2), 49)
    for axes in AXES:
        values = np.array([total(axes, n) for n in STEPS])
        p, k, _, _ = ellipsoid(u, v, axes)
        d.option(f"{axes} · n={STEPS[-1]} · 전곡률 {values[-1]/np.pi:.5f}π")
        d.surface(p, values=k, colorscale="Viridis")
        d.fig.data[-1].update(cmin=0, hoverinfo=None, hovertemplate="K=%{surfacecolor:.3f}<extra></extra>")
        d.chart(STEPS, values/np.pi, "전곡률 / π", xlabel="위도 분할 수")
        d.chart(STEPS, np.full(len(STEPS), 4), "4", RED, xlabel="위도 분할 수")
    return d.build()


if __name__ == "__main__":
    run(build_figure, "6.2.3")
