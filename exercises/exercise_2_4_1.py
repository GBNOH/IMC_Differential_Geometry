"""연습문제 2.4.1 · 임의속력곡선의 표구"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, BLUE, RED
from modules.figure_plotly import ACCENT, INK, xyz, run
from modules.exercise_geometry import frenet

TITLE = "2.4.1  ·  임의속력곡선의 표구"
POSITIONS = (-0.8, 0, 0.8)


def derivatives(t):
    c, s = np.cos(t), np.sin(t)
    ch, sh = np.cosh(t), np.sinh(t)
    yield xyz(t, t**2, t**3), xyz(1, 2*t, 3*t*t), xyz(0, 2, 6*t), xyz(0*t, 0, 6)
    yield xyz(ch, sh, t), xyz(sh, ch, 1), xyz(ch, sh, 0), xyz(sh, ch, 0)
    yield xyz(t-c, s, t), xyz(1+s, c, 1), xyz(c, -s, 0), xyz(-s, -c, 0)


def build_figure():
    d = Activity(TITLE, "빨강 T, 파랑 N, 검정 B를 움직여 곡률과 열률을 비교하자.", 1.5)
    t = np.linspace(-1.2, 1.2, 241)
    for letter, (p, v, a, j) in zip("abc", derivatives(t)):
        tangent, normal, binormal, k, tau = frenet(v, a, j)
        for pos in POSITIONS:
            i = np.argmin(abs(t-pos))
            d.option(f"({letter}) t={t[i]:g} · 속력 {np.linalg.norm(v[i]):.2f} · κ={k[i]:.2f} · τ={tau[i]:.2f}")
            d.curve(p, color=ACCENT, width=5)
            for w, color in [(tangent, RED), (normal, BLUE), (binormal, INK)]:
                d.vector(p[i], w[i], color=color)
            for values, label, color in [(k, "κ", BLUE), (tau, "τ", RED)]:
                d.chart(t, values, label, color)
                d.chart([t[i]], [values[i]], label, color, True)
    return d.build()


if __name__ == "__main__":
    run(build_figure, "2.4.1")
