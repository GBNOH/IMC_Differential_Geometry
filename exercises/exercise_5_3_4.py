"""연습문제 5.3.4 · 직교 방향의 법곡률 평균"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, BLUE, RED
from modules.figure_plotly import INK, graph, grid, run

TITLE = "5.3.4  ·  직교 방향의 법곡률 평균"
K1, K2 = 2, -1


def curvature(t):
    return K1*np.cos(t)**2 + K2*np.sin(t)**2


def build_figure():
    d = Activity(TITLE, "두 직교 법단면을 함께 돌리자. 각각의 법곡률이 달라져도 평균은 왜 일정한가?", 1.4)
    u, v = grid(n=41)
    d.surface(graph(u, v, K1/2, K2/2), opacity=0.45)
    a = np.linspace(0, 180, 181)
    f, g = curvature(np.deg2rad(a)), curvature(np.deg2rad(a+90))
    for y, name, color in [(f, "κₙ", RED), (g, "직교", BLUE), ((f+g)/2, "평균", INK)]:
        d.chart(a, y, name, color, xlabel="θ (°)")
    t = np.linspace(-1, 1, 101)
    for angle in range(0, 180, 15):
        d.option(f"θ={angle}° · 평균 {(f[angle]+g[angle])/2:.3f}")
        for offset, color in [(0, RED), (90, BLUE)]:
            s = np.deg2rad(angle+offset)
            d.curve(graph(t*np.cos(s), t*np.sin(s), K1/2, K2/2), color=color, width=7)
            d.chart([angle], [curvature(s)], "현재", color, True, "θ (°)")
    return d.build()


if __name__ == "__main__":
    run(build_figure, "5.3.4")
