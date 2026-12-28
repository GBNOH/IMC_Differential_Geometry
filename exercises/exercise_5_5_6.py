"""연습문제 5.5.6 · 자오선을 일정한 각으로 자르는 항해선"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, BLUE, RED
from modules.figure_plotly import TAU, grid, unit, xyz, run

TITLE = "5.5.6  ·  자오선을 일정한 각으로 자르는 항해선"
ANGLES = (15, 30, 45, 60, 75)
INTERVAL = (0.18, 1.5)


def build_figure():
    if not 0 < INTERVAL[0] < INTERVAL[1] or not all(0 < a < 90 for a in ANGLES):
        raise ValueError("양의 반지름 구간과 0°에서 90° 사이의 예각을 사용하세요.")
    d = Activity(TITLE, "z=u²인 회전면에서 항해선을 추적하자. 수치로 측정한 교차각은 일정한가?", 1.8)
    u, v = grid(INTERVAL, (0, TAU), 49)
    d.surface(xyz(u*np.cos(v), u*np.sin(v), u*u), opacity=0.42)
    for j in range(0, 48, 6):
        d.curve(xyz(u[:, j]*np.cos(v[:, j]), u[:, j]*np.sin(v[:, j]), u[:, j]**2), color=BLUE)
    r = np.linspace(*INTERVAL, 1001)
    for angle in ANGLES:
        rate = np.tan(np.deg2rad(angle))*np.sqrt(1+4*r*r)/r
        phi = np.r_[0, np.cumsum(np.diff(r)*(rate[:-1]+rate[1:])/2)]
        p = xyz(r*np.cos(phi), r*np.sin(phi), r*r)
        tangent = unit(np.gradient(p, r, axis=0, edge_order=2))
        meridian = unit(xyz(np.cos(phi), np.sin(phi), 2*r))
        measured = np.degrees(np.arccos(np.clip((tangent*meridian).sum(axis=1), -1, 1)))
        d.option(f"θ={angle}° · 최대 각도 오차 {np.max(abs(measured-angle)):.3f}°")
        d.curve(p, color=RED, width=7)
        d.chart(r, measured, "교차각 (°)", xlabel="반지름 u")
    d.fig.update_layout(yaxis2_range=[0, 90])
    return d.build(active=min(2, len(ANGLES)-1))


if __name__ == "__main__":
    run(build_figure, "5.5.6")
