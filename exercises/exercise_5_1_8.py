"""연습문제 5.1.8 · 방향미분이 존재하지 않는 방향"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import BLUE, Flat, RED
from modules.figure_plotly import run

TITLE = "5.1.8  ·  방향미분이 존재하지 않는 방향"
ANGLES = (90, 60, 30, 0)


def build_figure():
    d = Flat(TITLE, "f(x,y)=|x|의 그래프를 자른 단면이다. 왼쪽과 오른쪽 차분몫이 일치하는 방향은?",
             (-1.3, 1.3), (-1.1, 1.3), labels=("t", "f(tu)"))
    for a in ANGLES:
        c = round(abs(np.cos(np.deg2rad(a))), 12)
        d.option(f"방향 {a}° · 좌극한 {0-c:.3f} · 우극한 {c:.3f}")
        for sign, color in [(-1, BLUE), (1, RED)]:
            t = sign*np.linspace(0.001, 1, 100)
            d.line([[0, 0], [sign, c]], color)
            d.chart(t, np.abs(t*c)/t, "왼쪽" if sign < 0 else "오른쪽", color)
    return d.build(active=min(2, len(ANGLES)-1))


if __name__ == "__main__":
    run(build_figure, "5.1.8")
