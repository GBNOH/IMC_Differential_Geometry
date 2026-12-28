"""연습문제 4.2.5 · 이차식의 네 가지 모양"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity
from modules.figure_plotly import run

TITLE = "4.2.5  ·  이차식의 네 가지 모양"
CASES = np.array([(2, 1), (2, -1), (2, 0), (0, 0)])


def build_figure():
    d = Activity(TITLE, "z = ax² + by²  ·  빨강은 y=0, 파랑은 x=0 단면이다. 어느 단면이 직선이 되는가?", 1.6)
    for i, (a, b) in enumerate(CASES):
        label = "abcd"[i] if i < 4 else f"추가 {i-3}"
        d.option(f"({label})  a = {a},  b = {b}")
        d.quadratic(a, b)
    return d.build()


if __name__ == "__main__":
    run(build_figure, "4.2.5")
