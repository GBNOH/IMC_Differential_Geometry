"""연습문제 2.5.4 · 주면나선의 축과 경사도"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, BLUE
from modules.figure_plotly import ACCENT, unit, xyz, run

TITLE = "2.5.4  ·  주면나선의 축과 경사도"
POSITIONS = (-0.75, 0, 0.75)


def build_figure():
    d = Activity(TITLE, "빨강은 단위접선, 파랑은 축 방향이다. 평면곡선 (b)의 경사도는 얼마인가?", 0)
    for letter, bound in [("a", 1.5), ("b", 0.99)]:
        t = np.linspace(-bound, bound, 397)
        if letter == "a":
            p, v = xyz(2*t, t**2, t**3/3), xyz(2, 2*t, t**2)
            axis = unit([1, 0, 1])
        else:
            p = xyz((1+t)**1.5/3, (1-t)**1.5/3, np.sqrt(2))
            v = xyz(np.sqrt(1+t), -np.sqrt(1-t), 0)/2
            axis = unit([0, 0, 1])
        for pos in POSITIONS:
            i = np.argmin(abs(t-pos))
            angle = np.degrees(np.arccos(unit(v[i]) @ axis))
            d.option(f"({letter}) 매개변수 {t[i]:.2f} · 축 {axis.round(3)} · θ={angle:.1f}°")
            d.frame(bound)
            d.curve(p, color=ACCENT, width=6)
            d.vector(p[i], 0.7*unit(v[i]), "T")
            d.vector(p[i], 0.7*axis, "u", BLUE)
    return d.build()


if __name__ == "__main__":
    run(build_figure, "2.5.4")
