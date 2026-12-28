"""연습문제 4.6.1 · 법곡률벡터와 법곡률"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, BLUE, RED
from modules.figure_plotly import graph, grid, normal_graph, run

TITLE = "4.6.1  ·  법곡률벡터와 법곡률"
TIMES = (-1, -0.5, 0, 0.5, 1)


def components(t):
    v = np.array([2*t, 1, 4*t**3 + 2*t])
    a = np.array([2, 0, 12*t*t + 2])
    n = normal_graph(t*t, t, 1, 1)
    curvature = (a - (v@a)/(v@v)*v)/(v@v)
    return curvature, n, curvature @ n


def build_figure():
    d = Activity(TITLE, "파란 곡률벡터와 빨간 법선 성분이 겹쳐 보일 때, 오른쪽의 접평면 성분도 0인가?", 1.6)
    d.fig.update_scenes(camera_eye=dict(x=-0.35, y=-1.2, z=0.65))
    bound = max(1, np.max(np.abs(TIMES)))
    x, y = grid((-1, bound**2), (-bound, bound), n=41)
    d.surface(graph(x, y, 1, 1), opacity=0.45)
    t = np.linspace(-bound, bound, 201)
    d.curve(graph(t*t, t, 1, 1), width=5)
    # t=±1에서는 두 화살표가 거의 겹친다. 확대 배율과 무관한 실제 잔차를 별도로 표시한다.
    residual = [np.linalg.norm(k-kn*n) for k, n, kn in map(components, t)]
    d.chart(t, residual, "접평면 성분의 크기", BLUE)
    for t in TIMES:
        p = graph(t*t, t, 1, 1)
        k, n, kn = components(t)
        scale = 0.9/np.linalg.norm(k)
        d.option(f"t={t} · κ={np.linalg.norm(k):.6f} · κₙ={kn:.6f} · 화살표 ×{scale:.2f}")
        d.chart([t], [np.linalg.norm(k-kn*n)], "현재", RED, True)
        d.vector(p, scale*k, color=BLUE)
        d.vector(p, scale*kn*n)
        d.curve([p+scale*k, p+scale*kn*n], dash="dash")
    return d.build()


if __name__ == "__main__":
    run(build_figure, "4.6.1")
