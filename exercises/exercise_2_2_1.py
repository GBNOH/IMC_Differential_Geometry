"""연습문제 2.2.1 · 단위속력곡선의 이동표구"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, BLUE, RED
from modules.figure_plotly import ACCENT, INK, TAU, run
from modules.exercise_geometry import frenet

TITLE = "2.2.1  ·  단위속력곡선의 이동표구"
SAMPLES = 8


def build_figure():
    d = Activity(TITLE, "빨강 T, 파랑 N, 검정 B를 비교하자. 곡선이 놓인 평면에 수직인 벡터는?", 1.65)
    u = np.array([5, 0, -12]) / 13
    v = np.array([0, -1, 0])
    center = np.array([0, 8/13, 0])
    t = np.linspace(0, TAU, 241)[:, None]
    d.curve(center + u*np.cos(t) + v*np.sin(t), color=ACCENT, width=5)
    d.plane(center, u, v, size=1.1)
    for s in np.linspace(0, TAU, SAMPLES, endpoint=False):
        r = u*np.cos(s) + v*np.sin(s)
        velocity = -u*np.sin(s) + v*np.cos(s)
        tangent, normal, binormal, k, tau = frenet(velocity, -r, -velocity)
        d.option(f"s={s/np.pi:.2f}π · 속력 {np.linalg.norm(velocity):.2f} · κ={k:.2f} · τ={abs(tau):.2f}")
        for w, label, color in [(tangent, "T", RED), (normal, "N", BLUE), (binormal, "B", INK)]:
            d.vector(center+r, 0.7*w, label, color)
    return d.build()


if __name__ == "__main__":
    run(build_figure, "2.2.1")
