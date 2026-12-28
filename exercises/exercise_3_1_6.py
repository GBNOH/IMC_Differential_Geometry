"""연습문제 3.1.6 · 접선각과 대점"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import BLUE, Flat, RED
from modules.figure_plotly import run

TITLE = "3.1.6  ·  접선각과 대점"
A, B = 2, 1


def build_figure():
    if min(A, B) <= 0:
        raise ValueError("두 반축 A, B는 양수여야 합니다.")
    d = Flat(TITLE, "대점의 호장 변화율은 두 점의 곡률비다. 타원에서 이 비는 왜 항상 1인가?",
             (-A-1.2, A+1.2), (-B-1.2, B+1.2))
    t = np.linspace(-np.pi/2, 3*np.pi/2, 1201)
    p = np.column_stack((A*np.cos(t), B*np.sin(t)))
    theta = np.unwrap(np.arctan2(B*np.cos(t), -A*np.sin(t)))
    s = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
    d.line(p)
    d.chart(s, theta, "접선각", xlabel="호장 s")
    for angle in np.arange(0, 180, 30):
        pair = np.deg2rad([angle, angle+180])
        t0 = np.interp(pair, theta, t)
        k = A*B / ((A*np.sin(t0))**2 + (B*np.cos(t0))**2)**1.5
        d.option(f"θ={angle}° · 대점 {angle+180}° · 호장 변화율 {k[0]/k[1]:.3f}")
        pts = np.column_stack((A*np.cos(t0), B*np.sin(t0)))
        d.line(pts, dash="dot")
        for point, a, color in zip(pts, pair, (RED, BLUE)):
            d.vector(point, [np.cos(a), np.sin(a)], color)
            d.chart([np.interp(a, theta, s)], [a], "접점", color, True, "호장 s")
    return d.build()


if __name__ == "__main__":
    run(build_figure, "3.1.6")
