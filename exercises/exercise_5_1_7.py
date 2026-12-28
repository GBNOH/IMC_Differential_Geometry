"""연습문제 5.1.7 · 모든 직선 방향의 미분과 곡선 경로"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Flat, RED
from modules.figure_plotly import run

TITLE = "5.1.7  ·  모든 직선 방향의 미분과 곡선 경로"
ANGLES = (0, 30, 45, 75, 90)


def quotient(t, angle):
    a, b = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    if angle % 180 == 90:
        return np.zeros_like(t)
    return a*b*b/(a*a + t*t*b**4)


def build_figure():
    d = Flat(TITLE, "왼쪽은 접근 경로다. 모든 방향미분이 존재하면 함수도 원점에서 연속인가?", (-1.2, 1.2), (-1.2, 1.2))
    t = np.linspace(-1, 1, 401)
    for angle in ANGLES:
        q = quotient(t, angle)
        d.option(f"직선 {angle}° · 방향미분 {q[200]:.3f}")
        d.line(np.outer(t, [np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))]))
        d.chart(t, q, "차분몫의 연속 확장")
        d.chart([0], [q[200]], "극한", RED, True)
    d.option("확장 · x₁=x₂² 위의 함수값")
    d.line(np.column_stack((t*t, t)), RED)
    values = np.full_like(t, 0.5)
    for mask in (t < 0, t > 0):
        d.chart(t[mask], values[mask], "t≠0일 때 f")
    d.fig.data[-1].showlegend = False
    d.chart([0], [0], "원점의 f", RED, True)
    return d.build(active=min(2, max(0, len(ANGLES)-1)))


if __name__ == "__main__":
    run(build_figure, "5.1.7")
