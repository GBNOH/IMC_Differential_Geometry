"""연습문제 2.1.7 · 장미곡선의 세 접선"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import BLUE, Flat, RED
from modules.figure_plotly import run

TITLE = "2.1.7  ·  장미곡선의 세 접선"
ANGLES = (1, 2, 0)


def build_figure():
    d = Flat(TITLE, "세 번 모두 원점을 지난다. 위치가 같으면 접선도 같은가?", (-1.4, 1.4), (-1.35, 1.35))
    t = np.linspace(0, np.pi, 481)
    d.line(np.column_stack((np.cos(t), np.sin(t))) * np.sin(3*t)[:, None])
    for i in ANGLES:
        a = i*np.pi/3
        v = 3*(-1)**i * np.array([np.cos(a), np.sin(a)])
        d.option(f"t = {i}π/3 · 접선 방향 {v.round(3)} · 속력 {np.linalg.norm(v):.2f}")
        d.line([-0.4*v, 0.4*v], BLUE, "dash")
        d.vector([0, 0], 0.3*v, RED)
    return d.build()


if __name__ == "__main__":
    run(build_figure, "2.1.7")
