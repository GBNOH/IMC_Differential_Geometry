"""연습문제 5.7.7 · 맞춤표구와 측지선"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, BLUE
from modules.figure_plotly import ACCENT, INK, TAU, grid, sphere, run
from modules.exercise_geometry import sphere_circle

TITLE = "5.7.7  ·  맞춤표구와 측지선"
HEIGHTS = (0, 0.5, -0.5, 0.8)


def build_figure():
    d = Activity(TITLE, "빨강 T, 파랑 E₂ = U×T, 검정 dT/ds를 0.55배로 그렸다. dT/ds의 E₂ 성분은 언제 0인가?", 1.4)
    u, v = grid((0, TAU), (-np.pi/2, np.pi/2), 41)
    d.surface(sphere(u, v), opacity=0.3)
    t = np.linspace(0, TAU, 181)
    for h in HEIGHTS:
        p, tangent, n, radius = sphere_circle(t, h)
        e2 = np.cross(p, tangent)
        omega = (n*e2).sum(axis=1)/radius
        for i in (0, 60, 120):
            d.option(f"높이 {h} · 경도 {2*i}° · ω₁₂(T)={omega[i]:.3f}")
            d.curve(p, color=ACCENT, width=6)
            d.vector(p[i], 0.55*tangent[i])
            d.vector(p[i], 0.55*e2[i], color=BLUE)
            d.vector(p[i], 0.55*n[i]/radius, color=INK)
    return d.build()


if __name__ == "__main__":
    run(build_figure, "5.7.7")
