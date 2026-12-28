"""연습문제 6.1.4 · 제점 밖의 두 주곡선"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, BLUE, RED
from modules.figure_plotly import TAU, grid, torus, run

TITLE = "6.1.4  ·  제점 밖의 두 주곡선"
R, r = 1.5, 0.55
POSITIONS = [(0, 0), (1, np.pi/2), (2, np.pi), (3, 1)]


def build_figure():
    if not R > r > 0:
        raise ValueError("윤환면의 반지름은 R > r > 0이어야 합니다.")
    d = Activity(TITLE, "윤환면의 두 주곡선을 따라가자. 주곡률이 다른 두 방향의 내적을 확인하자.", 2.1)
    u, v = grid((0, TAU), (0, TAU), 49)
    d.surface(torus(u, v, R, r), opacity=0.45)
    t = np.linspace(0, TAU, 241)
    for a, b in POSITIONS:
        p = torus(a, b, R, r)
        e = np.array([-np.sin(a), np.cos(a), 0])
        f = np.array([-np.sin(b)*np.cos(a), -np.sin(b)*np.sin(a), np.cos(b)])
        k = -np.cos(b)/(R+r*np.cos(b))
        d.option(f"(u,v)=({a}, {b:.2f}) · κ₁={k:.2f} · κ₂={-1/r:.2f} · 내적 {abs(e@f):.2f}")
        d.curve(torus(t, b, R, r), color=RED, width=6)
        d.curve(torus(a, t, R, r), color=BLUE, width=6)
        d.vector(p, e)
        d.vector(p, f, color=BLUE)
        d.point(p, "p")
    return d.build()


if __name__ == "__main__":
    run(build_figure, "6.1.4")
