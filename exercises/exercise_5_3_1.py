"""연습문제 5.3.1 · 법선의 변화와 모양연산자"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, BLUE
from modules.figure_plotly import ACCENT, INK, TAU, grid, sphere, run
from modules.exercise_geometry import sphere_circle

TITLE = "5.3.1  ·  법선의 변화와 모양연산자"
RADIUS = 1.5


def build_figure():
    if RADIUS <= 0:
        raise ValueError("구면의 반지름은 양수여야 합니다.")
    d = Activity(TITLE, "구면의 바깥 법선 U를 따라가자. 파란 U′과 빨간 S(α′)는 어떤 관계인가?", 2)
    u, v = grid((0, TAU), (-np.pi/2, np.pi/2), 41)
    d.surface(sphere(u, v, RADIUS), opacity=0.23)
    t = np.linspace(0, TAU, 181)
    for h in (0, 0.6):
        p, tangent, _, r = sphere_circle(t, h)
        for i in (0, 45, 90, 135):
            d.option(f"높이 {h*RADIUS:g} · t={2*i}° · S의 배율 {(-1/RADIUS):.3f}")
            d.curve(RADIUS*p, color=ACCENT, width=5)
            d.curve(p, color=BLUE, dash="dash")
            d.vector(RADIUS*p[i], p[i], "U", INK)
            d.vector(p[i], r*tangent[i], "U′", BLUE)
            d.vector(RADIUS*p[i], -r*tangent[i], "S")
    return d.build()


if __name__ == "__main__":
    run(build_figure, "5.3.1")
