"""연습문제 4.5.10 · 원점에서의 점 분류"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity
from modules.figure_plotly import run

TITLE = "4.5.10  ·  원점에서의 점 분류"
C = 0.65


def build_figure():
    if not np.isfinite(C) or C <= 0:
        raise ValueError("c는 양수여야 합니다.")
    d = Activity(TITLE, "접평면 z=0을 기준으로 두 단면은 같은 쪽으로 휘는가?", 1.5)
    d.plane(size=1.1, opacity=0.22)
    d.option("7번 · z = y² − x²")
    d.quadratic(-1, 1)
    d.option(f"8번 · z = x² + {C}y²")
    d.quadratic(1, C)
    return d.build()


if __name__ == "__main__":
    run(build_figure, "4.5.10")
