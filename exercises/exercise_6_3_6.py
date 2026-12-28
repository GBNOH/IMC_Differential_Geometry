"""연습문제 6.3.6 · 구면 위 원의 곡률 분해"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, BLUE
from modules.figure_plotly import ACCENT, INK, TAU, grid, sphere, run
from modules.exercise_geometry import sphere_circle

TITLE = "6.3.6  ·  구면 위 원의 곡률 분해"
HEIGHTS = (-0.8, -0.5, 0, 0.5, 0.8)


def build_figure():
    d = Activity(TITLE, "검정 κN을 빨간 법선 성분과 파란 접평면 성분으로 나눈다. 대원에서 사라지는 성분은?", 1.45)
    u, v = grid((0, TAU), (-np.pi/2, np.pi/2), 41)
    d.surface(sphere(u, v), opacity=0.22)
    t = np.linspace(0, TAU, 181)
    for h in HEIGHTS:
        p, tangent, n, r = sphere_circle(t, h)
        normal = p[0]
        lateral = np.cross(normal, tangent[0])
        k = n[0]/r
        kn, kg = k@normal, k@lateral
        angle = np.degrees(np.arccos(n[0]@normal))
        d.option(f"h={h} · ψ={angle:.1f}° · κ={1/r:.3f} · κₙ={kn:.3f} · κg={kg:.3f}")
        d.curve(p, color=ACCENT, width=6)
        d.vector(normal, k, color=INK)
        d.vector(normal, kn*normal)
        d.vector(normal, kg*lateral, color=BLUE)
        d.curve([normal + kg*lateral, normal+k, normal + kn*normal], dash="dash")
    return d.build(active=min(3, len(HEIGHTS)-1))


if __name__ == "__main__":
    run(build_figure, "6.3.6")
