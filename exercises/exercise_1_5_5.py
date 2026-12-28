"""연습문제 1.5.5 · 평면 회전장"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import RED, plane
from modules.figure_plotly import ACCENT, run

TITLE = "1.5.5  ·  평면 회전장"
N = 11
SCALE = 0.14


def build_figure():
    if N < 3 or N % 2 == 0 or not 0 < SCALE <= 0.25:
        raise ValueError("N은 3 이상의 홀수, SCALE은 0보다 크고 0.25 이하여야 합니다.")
    fig = plane(TITLE, "V = (y, −x)  ·  원을 따라 방향을 읽고 원점까지 거리와 화살표 길이를 비교하자.",
                (-2.6, 2.6), (-2.6, 2.6))
    t = np.linspace(-2, 2, N)
    for x in t:
        for y in t:
            if x or y:
                fig.add_annotation(x=x + SCALE * y, y=y - SCALE * x, ax=x, ay=y,
                                   axref="x", ayref="y", arrowcolor=ACCENT,
                                   arrowwidth=1.6, arrowhead=3, text="", showarrow=True)
    for r in (1, 2):
        fig.add_shape(type="circle", x0=-r, x1=r, y0=-r, y1=r,
                      line=dict(width=1, dash="dot", color=RED))
    fig.add_scatter(x=[0], y=[0], mode="markers", marker_color=RED)
    return fig


if __name__ == "__main__":
    run(build_figure, "1.5.5")
