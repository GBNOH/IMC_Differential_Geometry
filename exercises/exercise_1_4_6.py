"""연습문제 1.4.6 · 점과 평면 사이의 거리"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, BLUE, RED
from modules.figure_plotly import unit, run

TITLE = "1.4.6  ·  점과 평면 사이의 거리"
NORMAL = np.array([1, -1, 2])
OFFSET = -1
HEIGHTS = (2, 1, 0, -1, -2)


def build_figure():
    d = Activity(TITLE, "빨간 수선과 파란 사선 중 더 짧은 쪽은? 점이 평면을 통과할 때를 비교하자.", 2)
    n = unit(NORMAL)
    u = unit(np.cross(n, np.eye(3)[np.argmin(abs(n))]))
    d.plane(-OFFSET*n/np.linalg.norm(NORMAL), u, np.cross(n, u), size=2)
    for h in HEIGHTS:
        p = (h - OFFSET/np.linalg.norm(NORMAL))*n + 0.4*u
        distance = (p @ NORMAL + OFFSET) / np.linalg.norm(NORMAL)
        foot = p - distance*n
        q = foot + u
        d.option(f"높이 {h:+g} · 수선 {abs(distance):.3f} · 사선 {np.linalg.norm(p-q):.3f}")
        d.point(p, "P = H" if np.isclose(distance, 0) else "P", color=RED)
        if not np.isclose(distance, 0):
            d.point(foot, "H")
        d.curve([p, foot], color=RED, width=6)
        d.curve([p, q], color=BLUE, width=5)
    return d.build()


if __name__ == "__main__":
    run(build_figure, "1.4.6")
