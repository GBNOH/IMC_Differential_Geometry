"""연습문제 3.2.2 · 세 반원의 전곡률"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import BLUE, Flat, RED
from modules.figure_plotly import TAU, run

TITLE = "3.2.2  ·  세 반원의 전곡률"
HEIGHT = np.sqrt(3)/2
SAMPLES = 241
ARCS = [((-0.5, HEIGHT), 4/3, -1), ((0.5, HEIGHT), 2/3, -1), ((0, 0), 0, 1)]


def build_figure():
    d = Flat(TITLE, "각 호의 곡률 크기는 1이다. 접합점을 제외하고 적분한 값과 부호 있는 회전량을 비교하자.", (-1.9, 1.9), (-1.25, 2.25))
    t = np.linspace(0, TAU, SAMPLES)
    for center, _, _ in ARCS:
        d.line(center + np.column_stack((np.cos(t), np.sin(t))), "#abc1c7", "dot", 1)
    for count in (1, 2, 3):
        d.option(f"{count}개 호 · 누적 전곡률 {count}π")
        turns = [0]
        for center, start, sign in ARCS[:count]:
            a = np.pi*start + sign*t/2
            d.line(center + np.column_stack((np.cos(a), np.sin(a))), RED if sign > 0 else BLUE)
            turns.append(turns[-1]+sign)
        x = np.arange(count+1)
        d.chart(x, x, "전곡률 / π", xlabel="호장 / π")
        d.chart(x, turns, "부호 회전 / π", BLUE, xlabel="호장 / π")
    return d.build(active=2)


if __name__ == "__main__":
    run(build_figure, "3.2.2")
