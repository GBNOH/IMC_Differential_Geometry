"""연습문제 2.1.6 · 정칙곡선 판정"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, RED
from modules.figure_plotly import ACCENT, TAU, xyz, run
from exercises.exercise_2_1_12 import CURVES

TITLE = "2.1.6  ·  정칙곡선 판정"
N = 481


def build_figure():
    d = Activity(TITLE, "세 곡선의 속력 최솟값을 비교하자. 자기교차는 속력이 0임을 뜻하는가?", 1.8)
    t = np.linspace(0, TAU, N)
    c, s = np.cos(t), np.sin(t)
    velocities = [xyz(-s, s-c, c), xyz(2*c, 4*s*c**2 - 2*s**3, 0), xyz(-s, -2*s*c, c)]
    curves = {label: f for label, _, _, f in CURVES}
    for letter, v in zip("abc", velocities):
        f = curves[f"연습 6({letter})"]
        speed = np.linalg.norm(v, axis=1)
        d.option(f"({letter}) · 표본 최소 속력 {speed.min():.3f}")
        d.curve(f(t), color=ACCENT, width=6)
        d.chart(t, speed, "속력")
        for i in sorted({0, np.argmin(speed), (N-1)//2, (N-1)//4}):
            d.vector(f(t[i]), 0.32*v[i])
            d.chart([t[i]], [speed[i]], "표본", RED, True)
            d.point(f(t[i]), color=RED)
    return d.build()


if __name__ == "__main__":
    run(build_figure, "2.1.6")
