"""연습문제 1.5.3 · 한 점에서의 접벡터"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, BLUE, RED
from modules.figure_plotly import ACCENT, run

TITLE = "1.5.3  ·  한 점에서의 접벡터"
P = np.array([1, 1, 0])
V = np.array([-2, 1, 1])
W = np.array([0, 1, 2])


def build_figure():
    d = Activity(TITLE, "p를 옮겨 다시 실행하자. 화살표의 성분도 달라지는가?", 3)
    d.point(P, "p")
    for vector, label, color in [(V, "v", ACCENT), (W, "w", BLUE),
                                 (-3 * V, "−3v", RED), (V + W, "v+w", "#773d92")]:
        d.arrow(P, vector, label, color=color)
    d.curve([P + V, P + V + W, P + W], dash="dash")
    d.option("(b) 합과 스칼라배")
    d.point(P + V + W, color="#773d92")
    d.option(f"(a) 3v − 3w = {3*(V-W)} 추가")
    d.arrow(P, 3 * (V - W), color=RED)
    d.point(P + 3 * (V - W), "3v−3w", color=RED)
    return d.build()


if __name__ == "__main__":
    run(build_figure, "1.5.3")
