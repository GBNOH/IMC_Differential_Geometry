"""연습문제 4.8.5 · 타원면에서 구면으로"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity
from modules.figure_plotly import TAU, grid, run
from modules.exercise_geometry import ellipsoid

TITLE = "4.8.5  ·  타원면에서 구면으로"
AXES = [(1.8, 1.2, 0.8), (1.5, 1.5, 1), (1.5, 1.5, 1.5)]
N = 49


def build_figure():
    d = Activity(TITLE, "안쪽 법선 기준이다. 반축을 같게 만들면 K와 H의 최댓값과 최솟값은?", 2)
    lon, lat = grid((0, TAU), (-np.pi/2, np.pi/2), N)
    for axes in AXES:
        p, k, h, _ = ellipsoid(lon, lat, axes)
        for label, f in [("K", k), ("H", h)]:
            d.option(f"{axes} · {label} 범위 {f.min():.3f} ~ {f.max():.3f}")
            d.surface(p, values=f, colorscale="Viridis")
            d.fig.data[-1].update(cmin=0, cmax=max(1, f.max()), showscale=True,
                                  colorbar=dict(title=label, len=0.7), hoverinfo=None,
                                  hovertemplate=label+"=%{surfacecolor:.4f}<extra></extra>")
    return d.build()


if __name__ == "__main__":
    run(build_figure, "4.8.5")
