"""연습문제 4.7.4 · 나선면의 수평 단면"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity, RED
from modules.figure_plotly import grid, xyz, run

TITLE = "4.7.4  ·  나선면의 수평 단면"
HEIGHTS = np.linspace(-np.pi, np.pi, 9)


def helicoid(u, z):
    return xyz(u * np.cos(z), u * np.sin(z), z)


def build_figure():
    d = Activity(TITLE, "x sin z − y cos z = 0  ·  높이가 π만큼 변하면 빨간 직선은 어떻게 되는가?", 3)
    limit = max(np.pi, np.max(np.abs(HEIGHTS)))
    u, z = grid((-2, 2), (-limit, limit), 81)
    d.patch(helicoid(u, z))
    for h in HEIGHTS:
        d.option(f"z = {h/np.pi:.2f}π")
        d.curve(helicoid(np.array([-2, 2]), h), color=RED, width=7)
    return d.build(active=len(HEIGHTS) // 2)


if __name__ == "__main__":
    run(build_figure, "4.7.4")
