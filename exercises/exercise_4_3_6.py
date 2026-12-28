"""연습문제 4.3.6 · 여섯 이차곡면"""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.exercise_plotly import Activity
from modules.figure_plotly import TAU, grid, sphere, xyz, run

TITLE = "4.3.6  ·  여섯 이차곡면"
A, B, C = 1.2, 0.9, 1.4


def quadrics():
    if min(A, B, C) <= 0:
        raise ValueError("A, B, C는 양수여야 합니다.")
    t, s = grid((0, TAU), (-1, 1), 65)
    x, y = A * np.cos(t), B * np.sin(t)
    yield "타원면", [sphere(t, s * np.pi / 2) * [A, B, C]]
    yield "일엽쌍곡면", [xyz(x * np.cosh(s), y * np.cosh(s), C * np.sinh(s))]
    r = (s + 1) / 2
    yield "이엽쌍곡면 · x축", [
        xyz(sign * A * np.cosh(r), y * np.sinh(r), C * np.cos(t) * np.sinh(r))
        for sign in (-1, 1)
    ]
    yield "타원포물면", [xyz(x * r, y * r, r**2)]
    u, v = grid(n=65)
    yield "쌍곡포물면", [xyz(A * u, B * v, u**2 - v**2)]
    r = np.maximum(r, 0.005)
    yield "추면 · 원점 제외", [xyz(x * r, y * r, sign * C * r) for sign in (-1, 1)]


def build_figure():
    d = Activity(TITLE, "같은 축척으로 돌려 보자. 연결된 조각의 수와 단면의 모양을 비교하자.", 2)
    for i, (name, surfaces) in enumerate(quadrics(), 1):
        d.option(f"({i}) {name}")
        for points in surfaces:
            d.patch(points)
    return d.build()


if __name__ == "__main__":
    run(build_figure, "4.3.6")
